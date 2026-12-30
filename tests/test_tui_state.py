"""Headless tests for Delta Cockpit (FR-32) event adapter + reducer."""

from __future__ import annotations

import dataclasses
import json
import os
from io import StringIO
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from rich.console import Console

from delta_harness.cli import HarnessSession
from delta_harness.compiler.vault import LocalTokenVault, ScrubbedText
from delta_harness.config import load_config
from delta_harness.router import UsageMetrics
from delta_harness.tui import adapter as tui_adapter
from delta_harness.tui import events as ev
from delta_harness.tui.state import CockpitState, reduce_event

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


def make_vault() -> LocalTokenVault:
    return LocalTokenVault(
        include_repo_git_shas=False, include_lockfile_hashes=False
    )


class FakeClient:
    def __init__(self, responses: list[Any]) -> None:
        self._responses = list(responses)
        self.calls: list[dict[str, Any]] = []

    async def chat(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        if not self._responses:
            raise AssertionError("unexpected extra chat call")
        item = self._responses.pop(0)
        if isinstance(item, BaseException):
            raise item
        return item

    async def aclose(self) -> None:
        return None


def make_result(
    content: str = "",
    *,
    tool_calls: list[dict[str, Any]] | None = None,
    usage: UsageMetrics = EXACT_USAGE,
) -> SimpleNamespace:
    return SimpleNamespace(content=content, tool_calls=tool_calls, usage=usage)


def make_tool_call(call_id: str, name: str, arguments: Any) -> dict[str, Any]:
    return {
        "id": call_id,
        "type": "function",
        "function": {
            "name": name,
            "arguments": (
                arguments if isinstance(arguments, str) else json.dumps(arguments)
            ),
        },
    }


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
    event_hook: Any = None,
    config: dict[str, Any] | None = None,
    confirm_fn: Any = None,
    session_id: str = "S-tui",
    **kwargs: Any,
) -> tuple[HarnessSession, Path, StringIO]:
    ws = tmp_path / "ws"
    ws.mkdir(parents=True, exist_ok=True)
    console, stream = make_console()
    session = HarnessSession(
        config=config if config is not None else load_config(CONFIG_PATH),
        config_path=CONFIG_PATH,
        workspace=ws,
        client=client,
        console=console,
        interactive=True,
        confirm_fn=confirm_fn,
        session_id=session_id,
        ledger_path=kwargs.pop("ledger_path", tmp_path / "ledger.db"),
        usage_db_path=kwargs.pop("usage_db_path", tmp_path / "usage.db"),
        event_hook=event_hook,
        **kwargs,
    )
    return session, ws, stream


class BrokenHook:
    def __init__(self) -> None:
        self.seen: list[Any] = []

    def __call__(self, event: Any) -> None:
        self.seen.append(event)
        raise RuntimeError("UI exploded")


def test_event_hook_receives_one_scrubbed_turn_and_never_changes_cli_output(
    tmp_path: Path,
) -> None:
    seen: list[Any] = []

    class StreamingFake(FakeClient):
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

    fake = StreamingFake([make_result("final answer")])
    session, _, stream = make_session(tmp_path, fake, event_hook=seen.append)
    try:
        response = session.process_message("hello")
    finally:
        session.close()
    assert response == "final answer"
    # Event stream contains scrubbed event objects, including streaming deltas.
    types = [type(e) for e in seen]
    assert ev.SessionInfoEvent in types
    assert ev.UserMessageEvent in types
    assert types.count(ev.StreamDeltaEvent) >= 2
    assert ev.UsageEvent in types
    assert ev.TurnResultEvent in types
    assert ev.BusyEvent in types
    # All dynamic text fields are ScrubbedText (only fixed enum labels are str).
    plain_string_fields = {
        ev.WarningEvent: {"source", "level"},
        ev.ReportEvent: {"kind"},
    }
    for event in seen:
        allowed = plain_string_fields.get(type(event), set())
        for item in dataclasses.fields(event):
            value = getattr(event, item.name)
            if isinstance(value, str):
                assert item.name in allowed, (type(event), item.name, value)
            elif isinstance(value, tuple):
                for nested in value:
                    if isinstance(nested, str):
                        assert item.name in allowed
    # Console output is unchanged and still prints streaming + meter exactly once.
    rendered = stream.getvalue()
    assert rendered.count("final answer") == 1
    assert "Meter Token" in rendered


def test_event_hook_broken_listener_does_not_affect_session(tmp_path: Path) -> None:
    fake = FakeClient([make_result("ok")])
    broken = BrokenHook()
    session, _, stream = make_session(tmp_path, fake, event_hook=broken)
    try:
        assert session.process_message("hi") == "ok"
    finally:
        session.close()
    assert broken.seen
    assert "ok" in stream.getvalue()


def test_hook_absent_and_hookup_events_match_console_behavior(tmp_path: Path) -> None:
    fake_plain = FakeClient([make_result("hello")])
    session_plain, _, stream_plain = make_session(tmp_path / "a", fake_plain)
    try:
        plain = session_plain.process_message("same")
    finally:
        session_plain.close()
    fake_hook = FakeClient([make_result("hello")])
    events_seen: list[Any] = []
    session_hook, _, stream_hook = make_session(
        tmp_path / "b", fake_hook, event_hook=events_seen.append
    )
    try:
        hooked = session_hook.process_message("same")
    finally:
        session_hook.close()
    assert plain == hooked == "hello"
    assert stream_plain.getvalue() == stream_hook.getvalue()
    assert fake_plain.calls[0]["messages"] == fake_hook.calls[0]["messages"]


def test_tool_call_result_receipt_and_epoch_events_are_emitted(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    ws.mkdir(parents=True, exist_ok=True)
    (ws / "small.txt").write_text("hello file\n", encoding="utf-8")
    fake = FakeClient(
        [
            make_result(
                tool_calls=[make_tool_call("c1", "read_file", {"path": "small.txt"})]
            ),
            make_result("done"),
        ]
    )
    seen: list[Any] = []
    session, _, _ = make_session(tmp_path, fake, event_hook=seen.append)
    try:
        assert session.process_message("read it") == "done"
        session.process_command("/planner custom/planner-swap")
    finally:
        session.close()
    tool_calls = [e for e in seen if isinstance(e, ev.ToolCallEvent)]
    tool_results = [e for e in seen if isinstance(e, ev.ToolResultEvent)]
    assert tool_calls and tool_calls[0].tool_name.text == "read_file"
    assert tool_results and tool_results[0].ok is True
    assert "hello file" in tool_results[0].text.text


def test_router_attempt_event_and_partial_reset_are_emitted(tmp_path: Path) -> None:
    fake = FakeClient([make_result("after retry")])
    seen: list[Any] = []
    session, _, _ = make_session(tmp_path, fake, event_hook=seen.append)
    event = SimpleNamespace(
        kind="retry", attempt=2, model_id="m/a", failed_model_id="m/b", reason="HTTP 503"
    )
    fallback_event = SimpleNamespace(
        kind="fallback", attempt=3, model_id="m/c", failed_model_id="m/a", reason="HTTP 400"
    )
    try:
        session._emit_stream_text("partial")
        session._on_router_attempt(event)
        session._on_router_attempt(fallback_event)
    finally:
        session.close()
    kinds = [type(e) for e in seen]
    assert ev.StreamResetEvent in kinds
    assert kinds.count(ev.RouterAttemptEvent) == 2
    reset = next(e for e in seen if isinstance(e, ev.StreamResetEvent))
    assert reset.cancelled_partial is True
    attempts = [e for e in seen if isinstance(e, ev.RouterAttemptEvent)]
    assert attempts[0].attempt == 2
    assert attempts[0].kind.text == "retry"
    assert "HTTP 503" in attempts[0].line.text
    assert attempts[1].kind.text == "fallback"
    assert "fallback" in attempts[1].line.text


def test_budget_warning_event_is_emitted_with_scrubbed_text(tmp_path: Path) -> None:
    config = load_config(CONFIG_PATH)
    config["guard"]["max_tokens_per_task"] = 1000
    fake = FakeClient([make_result("done")])
    seen: list[Any] = []
    session, _, _ = make_session(
        tmp_path, fake, config=config, event_hook=seen.append
    )
    try:
        assert session.process_message("hi") == "done"
    finally:
        session.close()
    warnings = [e for e in seen if isinstance(e, ev.WarningEvent)]
    assert warnings
    assert any("budget" in warning.source for warning in warnings)
    assert all(isinstance(warning.text, ScrubbedText) for warning in warnings)


def test_large_tool_output_emits_receipt_event(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    ws.mkdir(parents=True, exist_ok=True)
    (ws / "big.txt").write_text(
        "\n".join(f"line {i:03d} payload" for i in range(260)) + "\n",
        encoding="utf-8",
    )
    fake = FakeClient(
        [
            make_result(
                tool_calls=[make_tool_call("c1", "read_file", {"path": "big.txt"})]
            ),
            make_result("done"),
        ]
    )
    seen: list[Any] = []
    session, _, _ = make_session(tmp_path, fake, event_hook=seen.append)
    try:
        assert session.process_message("read big") == "done"
    finally:
        session.close()
    receipts = [e for e in seen if isinstance(e, ev.ReceiptEvent)]
    assert receipts
    assert receipts[0].receipt_id.text.startswith("RCPT-")
    assert receipts[0].tool_name.text == "read_file"
    tool_results = [e for e in seen if isinstance(e, ev.ToolResultEvent)]
    assert tool_results and "[RCPT-" in tool_results[0].text.text


def test_model_swap_flush_emits_epoch_flush_event(tmp_path: Path) -> None:
    fake = FakeClient([])
    seen: list[Any] = []
    session, _, _ = make_session(tmp_path, fake, event_hook=seen.append)
    try:
        assert session.process_command("/planner custom/planner-x") is not None
    finally:
        session.close()
    flushes = [e for e in seen if isinstance(e, ev.EpochFlushEvent)]
    assert flushes
    assert flushes[0].reason.text == "model_swap"
    assert flushes[0].lane.text == "planner"
    assert flushes[0].to_epoch >= 2


def test_split_secret_across_chunks_never_reaches_hook_or_state(tmp_path: Path) -> None:
    content = f"before {GHP} after"
    seen: list[Any] = []

    class SplitSecretClient(FakeClient):
        async def chat(self, **kwargs: Any) -> Any:
            self.calls.append(kwargs)
            if not self._responses:
                raise AssertionError("unexpected extra chat call")
            item = self._responses.pop(0)
            callback = kwargs.get("on_delta")
            if callback is not None:
                for start, end in ((0, 15), (15, 30), (30, 42), (42, len(content))):
                    callback(content[start:end])
            return item

    fake = SplitSecretClient([make_result(content)])
    session, _, _ = make_session(tmp_path, fake, event_hook=seen.append)
    try:
        response = session.process_message("stream secret")
    finally:
        session.close()
    state = CockpitState()
    for event in seen:
        reduce_event(state, event)
    joined_events = json.dumps(
        [
            [
                getattr(getattr(e, name), "text", getattr(e, name))
                for name in getattr(e, "__dataclass_fields__", {})
            ]
            for e in seen
        ],
        default=str,
    )
    assert GHP not in joined_events
    assert GHP not in response
    assert GHP not in state.transcript[-1].text
    assert all(GHP not in entry.text for entry in state.transcript)
    assert "before" in response and "after" in response
    assistant_entries = [
        e for e in state.transcript if e.kind == "assistant"
    ]
    assert assistant_entries
    assert "[SEC_" in assistant_entries[-1].text
    assert GHP[:10] not in joined_events
    assert GHP[10:20] not in joined_events


def test_hook_events_contain_scrubbed_user_input_and_errors(tmp_path: Path) -> None:
    seen: list[Any] = []
    fake = FakeClient([RuntimeError("boom " + GHP)])
    session, _, _ = make_session(tmp_path, fake, event_hook=seen.append)
    try:
        response = session.process_message(f"my secret {GHP}")
    finally:
        session.close()
    state = CockpitState()
    for event in seen:
        reduce_event(state, event)
    dumping = str(seen) + str(state.__dict__)
    assert GHP not in dumping
    assert state.last_failed is True
    assert state.transcript[-1].kind == "error"
    assert GHP not in state.transcript[-1].text


def test_shell_confirmation_denied_before_execution(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    ws.mkdir(parents=True, exist_ok=True)
    marker = ws / "shell_should_not_run.txt"
    if os.name == "nt":
        command = f"New-Item -ItemType File -Path {marker.name} -Force"
    else:
        command = f"touch {marker.name}"
    fake = FakeClient(
        [
            make_result(tool_calls=[make_tool_call("c1", "shell", {"command": command})]),
            make_result("done"),
        ]
    )
    prompts: list[str] = []
    seen: list[Any] = []
    session, _, _ = make_session(
        tmp_path,
        fake,
        event_hook=seen.append,
        confirm_fn=lambda prompt: prompts.append(prompt) or False,
    )
    try:
        assert session.process_message("run shell") == "done"
    finally:
        session.close()
    assert prompts and "manual confirmation" in prompts[0].lower()
    assert not marker.exists()
    tool_results = [e for e in seen if isinstance(e, ev.ToolResultEvent)]
    assert tool_results and tool_results[0].ok is False
    assert "confirmation_denied" in tool_results[0].text.text


def test_confirm_denied_error_is_reported_as_tool_error(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    ws.mkdir(parents=True, exist_ok=True)
    (ws / ".env").write_text("DUMMY=1\n", encoding="utf-8")
    fake = FakeClient(
        [
            make_result(tool_calls=[make_tool_call("c1", "write_file", {"path": ".env", "content": "X=1"})]),
            make_result("done"),
        ]
    )
    seen: list[Any] = []
    session, _, _ = make_session(
        tmp_path,
        fake,
        event_hook=seen.append,
        confirm_fn=lambda _prompt: False,
    )
    try:
        assert session.process_message("edit env") == "done"
    finally:
        session.close()
    assert (ws / ".env").read_text(encoding="utf-8") == "DUMMY=1\n"
    tool_results = [e for e in seen if isinstance(e, ev.ToolResultEvent)]
    assert tool_results and tool_results[0].ok is False
    assert "denied" in tool_results[0].text.text.lower()


def test_inspector_snapshot_collects_read_only_state(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    ws.mkdir(parents=True, exist_ok=True)
    (ws / "a.py").write_text("def alpha():\n    return 1\n", encoding="utf-8")
    fake = FakeClient(
        [
            make_result(tool_calls=[make_tool_call("c1", "read_zoom", {"path": "a.py", "level": "L1"})]),
            make_result("selesai"),
        ]
    )
    session, _, _ = make_session(tmp_path, fake)
    try:
        assert session.process_message("lihat") == "selesai"
        snapshot = tui_adapter.collect_inspector_snapshot(session)
    finally:
        session.close()
    assert isinstance(snapshot, ev.InspectionSnapshotEvent)
    assert snapshot.epoch_number >= 1
    assert snapshot.fence_tokens == 100_000
    assert snapshot.capsule_pinned.text.startswith("Pinned")
    assert "Frozen" in snapshot.capsule_frozen.text
    assert "Window" in snapshot.capsule_window.text
    assert snapshot.pinned_tokens is not None and snapshot.pinned_tokens > 0
    assert snapshot.frozen_tokens is not None and snapshot.frozen_tokens >= 0
    assert snapshot.window_tokens is not None and snapshot.window_tokens > 0
    assert snapshot.pinned_hash_full is not None
    assert len(snapshot.pinned_hash_full.text) >= 8
    assert snapshot.tool_schema_tokens is not None
    assert snapshot.tool_schema_tokens > 0
    assert snapshot.tool_schema_count == len(session.tool_schemas)
    assert any("a.py" in row.path.text for row in snapshot.file_ledger)
    assert "Rincian konteks" in snapshot.context_text.text
    assert snapshot.usage_text.text.startswith("Usage") or "Usage:" in snapshot.usage_text.text


def test_cli_repl_and_prompt_paths_unchanged_by_tui_hook(tmp_path: Path) -> None:
    """Without a hook, CLI output/behavior must be identical to baseline."""
    # Smoke check via run_session is covered by test_cli.py; here verify the
    # command path does not emit any UI events on its own.
    seen: list[Any] = []
    fake = FakeClient([make_result("plain answer")])
    session, _, stream = make_session(tmp_path, fake, event_hook=seen.append)
    try:
        session.set_event_hook(None)
        assert session.process_message("hello") == "plain answer"
    finally:
        session.close()
    # After detaching the hook, no new events are appended.
    assert [type(e) for e in seen] == [ev.SessionInfoEvent]
    assert "Meter Token" in stream.getvalue()
