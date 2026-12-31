"""Tests for v0.4 token awareness: /context, pre-send estimate, budget
warnings, cache-break alarm and end-of-task summary (FR-16..FR-20)."""

from __future__ import annotations

import copy
import json
from io import StringIO
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from rich.console import Console

from delta_harness import awareness
from delta_harness.cli import HarnessSession, run_session
from delta_harness.config import load_config
from delta_harness.ledger.capsule import Capsule, Layer
from delta_harness.router import UsageMetrics

CONFIG_PATH = Path(__file__).resolve().parent / "fixtures" / "harness.config.json"

EXACT_USAGE = UsageMetrics(
    input_tokens=1000,
    cached_tokens=400,
    cache_write_tokens=0,
    output_tokens=100,
    usage_status="exact",
    t_miss=600,
)


class FakeClient:
    """Minimal async client that replays a fixed sequence of responses."""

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


class NoChatClient:
    async def chat(self, **kwargs: Any) -> Any:  # pragma: no cover - must not run
        raise AssertionError("slash command must not call the LLM")


def make_result(
    content: str = "",
    *,
    tool_calls: list[dict[str, Any]] | None = None,
    usage: UsageMetrics = EXACT_USAGE,
) -> SimpleNamespace:
    return SimpleNamespace(content=content, tool_calls=tool_calls, usage=usage)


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
    config: dict[str, Any] | None = None,
    console: Console | None = None,
    **kwargs: Any,
) -> tuple[HarnessSession, StringIO]:
    ws = tmp_path / "ws"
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
        session_id=kwargs.pop("session_id", "S-awareness"),
        ledger_path=kwargs.pop("ledger_path", tmp_path / "ledger.db"),
        usage_db_path=kwargs.pop("usage_db_path", tmp_path / "global_usage.db"),
        project_hash="test-project",
        **kwargs,
    )
    return session, stream


def make_layer_capsule() -> Capsule:
    return Capsule(
        pinned_prefix=Layer(
            name="pinned_prefix",
            messages=({"role": "system", "content": "system prompt"},),
            token_estimate=100,
        ),
        frozen=Layer(
            name="frozen",
            messages=({"role": "system", "content": "[Repo Map L0]\nmap"},),
            token_estimate=10,
        ),
        window=Layer(
            name="window",
            messages=(
                {
                    "role": "tool",
                    "tool_call_id": "call-file",
                    "content": "file line\n" * 40,
                },
                {
                    "role": "tool",
                    "tool_call_id": "call-log",
                    "content": "log line\n" * 40,
                },
                {
                    "role": "tool",
                    "tool_call_id": "call-other",
                    "content": "x" * 400,
                },
                {"role": "user", "content": "hello"},
            ),
            token_estimate=500,
        ),
        total_tokens=610,
        pinned_prefix_hash="hash",
    )


# --- FR-16: /context breakdown ----------------------------------------------


def test_context_breakdown_has_five_estimated_sections(tmp_path: Path) -> None:
    session, _ = make_session(tmp_path, NoChatClient())
    try:
        breakdown = session.context_breakdown()
        names = [name for name, _tokens in breakdown.sections]
        assert names == [
            "System prompt",
            "Skema tool",
            "File",
            "Log",
            "Riwayat",
        ]
        assert breakdown.total == sum(tokens for _name, tokens in breakdown.sections)
        assert breakdown.total > 0
        rendered = breakdown.render()
        assert "Rincian konteks" in rendered
        assert "estimasi" in rendered
        assert f"Total: {breakdown.total} token" in rendered
        for name in names:
            assert name in rendered
    finally:
        session.close()


def test_context_breakdown_classifies_file_log_and_history() -> None:
    capsule = make_layer_capsule()
    schemas = [{"type": "function", "function": {"name": "read_file"}}]
    breakdown = awareness.build_context_breakdown(
        capsule,
        system_prompt="system prompt",
        tool_schemas=schemas,
        tool_categories={"call-file": "file", "call-log": "log"},
    )
    expected_schema_tokens = max(1, (len(json.dumps(schemas)) + 3) // 4)
    assert breakdown.tokens("Skema tool") == expected_schema_tokens
    assert breakdown.total == capsule.total_tokens + expected_schema_tokens
    assert breakdown.tokens("File") > 0
    assert breakdown.tokens("Log") > 0
    assert breakdown.tokens("Riwayat") > 0
    assert breakdown.tokens("System prompt") > 0
    assert sum(tokens for _name, tokens in breakdown.sections) == (
        capsule.total_tokens + expected_schema_tokens
    )


def test_context_breakdown_estimates_full_serialized_tool_schemas(
    tmp_path: Path,
) -> None:
    session, _ = make_session(tmp_path, NoChatClient())
    try:
        breakdown = session.context_breakdown()
        expected_schema_tokens = max(
            1, (len(json.dumps(session.tool_schemas)) + 3) // 4
        )
        assert breakdown.tokens("Skema tool") == expected_schema_tokens
        assert expected_schema_tokens > 1000
        assert breakdown.total == sum(tokens for _name, tokens in breakdown.sections)
    finally:
        session.close()


def test_context_breakdown_uses_filtered_tool_schemas_when_denied(
    tmp_path: Path,
) -> None:
    config = copy.deepcopy(load_config(CONFIG_PATH))
    denied = ["shell", "write_file"]
    config["runtime"]["denied_tools"] = denied
    client = FakeClient([make_result("ok")])
    session, _ = make_session(tmp_path, client, config=config)
    try:
        visible_names = [
            schema["function"]["name"] for schema in session.tool_schemas
        ]
        assert all(name not in visible_names for name in denied)
        expected_schema_tokens = max(
            1, (len(json.dumps(session.tool_schemas)) + 3) // 4
        )
        breakdown = session.context_breakdown()
        assert breakdown.tokens("Skema tool") == expected_schema_tokens
        assert breakdown.total == sum(tokens for _name, tokens in breakdown.sections)

        assert session.process_message("hello") == "ok"
        assert client.calls[0]["tools"] == session.tool_schemas
        assert session.task_summary.sources["Skema tool"] == expected_schema_tokens
    finally:
        session.close()


def test_context_slash_command_prints_breakdown_without_llm(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    inputs = iter(["/context", "/exit"])
    monkeypatch.setattr("builtins.input", lambda prompt="": next(inputs))
    console, stream = make_console()
    code, output = run_session(
        config_path=CONFIG_PATH,
        workspace=tmp_path / "ws",
        client=NoChatClient(),
        console=console,
        session_id="S-context",
        ledger_path=tmp_path / "ledger.db",
        usage_db_path=tmp_path / "usage.db",
    )
    assert code == 0
    assert output == ""
    rendered = stream.getvalue()
    assert "Rincian konteks" in rendered
    assert "estimasi" in rendered
    for name in ("System prompt", "Skema tool", "File", "Log", "Riwayat"):
        assert name in rendered


# --- FR-17: pre-send estimate ------------------------------------------------


def test_pre_send_estimator_warns_above_twice_session_median() -> None:
    estimator = awareness.PreSendEstimator()
    assert estimator.check(1000) is None
    assert estimator.check(1100) is None
    warning = estimator.check(5000)
    assert warning is not None
    assert "Peringatan pra-kirim" in warning
    assert "2x median sesi" in warning
    assert "5000" in warning
    assert estimator.check(1200) is None


class RecordingClient:
    """Fake client that snapshots console output at each call."""

    def __init__(self, stream: StringIO) -> None:
        self.stream = stream
        self.rendered_at_call: list[str] = []

    async def chat(self, **kwargs: Any) -> Any:
        self.rendered_at_call.append(self.stream.getvalue())
        return make_result("ok")


def test_pre_send_warning_prints_before_request_is_sent(tmp_path: Path) -> None:
    console, stream = make_console()
    client = RecordingClient(stream)
    session, _stream = make_session(tmp_path, client, console=console)
    try:
        session.pre_send_estimator.record(10)
        session.pre_send_estimator.record(10)
        assert session.process_message("hello") == "ok"
    finally:
        session.close()
    assert len(client.rendered_at_call) == 1
    assert "Peringatan pra-kirim" in client.rendered_at_call[0]
    assert "2x median sesi" in client.rendered_at_call[0]
    assert "Peringatan pra-kirim" in stream.getvalue()


def test_fr16_fr17_fr20_use_same_schema_aware_estimate(tmp_path: Path) -> None:
    captured: list[int] = []

    class CaptureClient:
        async def chat(self, **kwargs: Any) -> Any:
            # While the request is in flight the capsule state matches the
            # breakdown computed inside _task_loop.
            captured.append(session.context_breakdown().total)
            return make_result("ok")

    session, stream = make_session(tmp_path, CaptureClient())
    try:
        session.pre_send_estimator.record(10)
        session.pre_send_estimator.record(10)
        assert session.process_message("hello") == "ok"
        expected_schema_tokens = max(
            1, (len(json.dumps(session.tool_schemas)) + 3) // 4
        )
        assert len(captured) == 1
        estimated = captured[0]
        assert session.pre_send_estimator.estimates[-1] == estimated
        assert f"request ini {estimated} token" in stream.getvalue()
        assert session.task_summary.requests == 1
        assert session.task_summary.total == estimated + EXACT_USAGE.output_tokens
        assert session.task_summary.sources["Skema tool"] == expected_schema_tokens
    finally:
        session.close()


# --- FR-18: budget warnings --------------------------------------------------


def make_guard(tmp_path: Path) -> Any:
    from delta_harness.guard import BudgetGuard

    cfg = load_config(CONFIG_PATH)
    cfg.setdefault("runtime", {})["global_usage_db"] = None
    return BudgetGuard(cfg, usage_db_path=None)


def test_budget_warnings_fire_once_at_50_and_80_task(tmp_path: Path) -> None:
    guard = make_guard(tmp_path)
    guard.reset_task("T-1")
    limit = guard.max_tokens_per_task
    guard.task_budget_used = 0.49 * limit
    assert guard.check_budget_warnings() == []

    guard.task_budget_used = 0.50 * limit
    warnings = guard.check_budget_warnings()
    assert len(warnings) == 1
    assert "50%" in warnings[0]
    assert "tugas" in warnings[0]
    assert guard.check_budget_warnings() == []

    guard.task_budget_used = 0.85 * limit
    warnings = guard.check_budget_warnings()
    assert len(warnings) == 1
    assert "80%" in warnings[0]
    assert guard.check_budget_warnings() == []

    # A new task resets the task-level thresholds only.
    guard.reset_task("T-2")
    guard.task_budget_used = 0.5 * limit
    assert len(guard.check_budget_warnings()) == 1


def test_budget_warnings_daily_fire_once(tmp_path: Path) -> None:
    guard = make_guard(tmp_path)
    daily_limit = guard.max_tokens_per_day
    assert guard.check_budget_warnings(daily_used=0.49 * daily_limit) == []
    warnings = guard.check_budget_warnings(daily_used=0.5 * daily_limit)
    assert len(warnings) == 1
    assert "harian" in warnings[0]
    assert "50%" in warnings[0]
    assert guard.check_budget_warnings(daily_used=0.6 * daily_limit) == []
    warnings = guard.check_budget_warnings(daily_used=0.8 * daily_limit)
    assert len(warnings) == 1
    assert "80%" in warnings[0]
    assert guard.check_budget_warnings(daily_used=0.9 * daily_limit) == []


def test_session_prints_budget_warnings_at_thresholds(tmp_path: Path) -> None:
    console, stream = make_console()
    session, _stream = make_session(tmp_path, FakeClient([make_result("ok")]), console=console)
    try:
        session.guard.max_tokens_per_task = 1000
        assert session.process_message("hello") == "ok"
    finally:
        session.close()
    rendered = stream.getvalue()
    assert rendered.count("Peringatan budget tugas: 50%") == 1
    assert rendered.count("Peringatan budget tugas: 80%") == 1


# --- FR-19: cache-break alarm ------------------------------------------------


def test_cache_break_alarm_fires_above_30_points_with_hash_comparison() -> None:
    alarm = awareness.CacheBreakAlarm()
    prefix = "a" * 64
    assert alarm.record(
        input_tokens=1000, cached_tokens=800, prefix_hash=prefix
    ) is None
    message = alarm.record(
        input_tokens=1000, cached_tokens=400, prefix_hash=prefix
    )
    assert message is not None
    assert "Alarm cache pecah" in message
    assert "turun 40.0 poin" in message
    assert "80.0% -> 40.0%" in message
    assert "Perbandingan hash prefix: sama" in message
    assert prefix[:12] in message


def test_cache_break_alarm_reports_changed_prefix_hash() -> None:
    alarm = awareness.CacheBreakAlarm()
    old_hash = "a" * 64
    new_hash = "b" * 64
    alarm.record(input_tokens=1000, cached_tokens=900, prefix_hash=old_hash)
    message = alarm.record(
        input_tokens=1000, cached_tokens=100, prefix_hash=new_hash
    )
    assert message is not None
    assert "Perbandingan hash prefix: berubah" in message
    assert old_hash[:12] in message
    assert new_hash[:12] in message


def test_cache_break_alarm_ignores_small_drops_and_zero_input() -> None:
    alarm = awareness.CacheBreakAlarm()
    alarm.record(input_tokens=1000, cached_tokens=800, prefix_hash="h")
    assert alarm.record(input_tokens=1000, cached_tokens=600, prefix_hash="h") is None
    zero = awareness.CacheBreakAlarm()
    assert zero.record(input_tokens=0, cached_tokens=0, prefix_hash="h") is None
    assert zero.record(input_tokens=1000, cached_tokens=900, prefix_hash="h") is None
    assert zero.record(input_tokens=1000, cached_tokens=100, prefix_hash="h") is not None


def test_session_prints_cache_break_alarm(tmp_path: Path) -> None:
    high = UsageMetrics(
        input_tokens=1000,
        cached_tokens=800,
        cache_write_tokens=0,
        output_tokens=100,
        usage_status="exact",
        t_miss=200,
    )
    low = UsageMetrics(
        input_tokens=1000,
        cached_tokens=400,
        cache_write_tokens=0,
        output_tokens=100,
        usage_status="exact",
        t_miss=600,
    )
    console, stream = make_console()
    client = FakeClient([make_result("one", usage=high), make_result("two", usage=low)])
    session, _stream = make_session(tmp_path, client, console=console)
    try:
        assert session.process_message("first") == "one"
        assert "Alarm cache pecah" not in stream.getvalue()
        assert session.process_message("second") == "two"
    finally:
        session.close()
    rendered = stream.getvalue()
    assert "Alarm cache pecah" in rendered
    assert "turun 40.0 poin" in rendered
    assert "Perbandingan hash prefix: sama" in rendered
    assert session.pinned_prefix_hash[:12] in rendered


# --- FR-20: end-of-task summary ----------------------------------------------


def test_task_summary_tracks_total_and_top_three_sources() -> None:
    summary = awareness.TaskTokenSummary()
    breakdown = awareness.ContextBreakdown(
        sections=(
            ("System prompt", 100),
            ("Skema tool", 50),
            ("File", 400),
            ("Log", 300),
            ("Riwayat", 200),
        ),
        total=1050,
    )
    summary.add_request(breakdown, output_tokens=100)
    assert summary.requests == 1
    assert summary.total == 1150
    assert summary.top_sources(3) == [
        ("File", 400),
        ("Log", 300),
        ("Riwayat", 200),
    ]
    rendered = summary.render()
    assert "Ringkasan tugas" in rendered
    assert "estimasi" in rendered
    assert "Total: 1150 token" in rendered
    assert "Sumber terbesar" in rendered
    for name, tokens in (("File", 400), ("Log", 300), ("Riwayat", 200)):
        assert f"{name}: {tokens} token" in rendered
    assert "Output: 100 token" not in rendered.split("Sumber terbesar", 1)[1]


def test_task_summary_skips_zero_sources_and_resets() -> None:
    summary = awareness.TaskTokenSummary()
    breakdown = awareness.ContextBreakdown(
        sections=(("System prompt", 10), ("File", 0)),
        total=10,
    )
    summary.add_request(breakdown, output_tokens=0)
    assert summary.top_sources(3) == [("System prompt", 10)]
    summary.reset()
    assert summary.requests == 0
    assert summary.total == 0
    assert summary.top_sources(3) == []


def test_session_prints_task_summary_when_task_completes(tmp_path: Path) -> None:
    console, stream = make_console()
    session, _stream = make_session(
        tmp_path, FakeClient([make_result("done")]), console=console
    )
    try:
        assert session.process_message("hello") == "done"
        summary = session.task_summary
        assert summary.requests == 1
        assert summary.total > 0
        top = summary.top_sources(3)
        assert len(top) == 3
    finally:
        session.close()
    rendered = stream.getvalue()
    assert "Ringkasan tugas" in rendered
    assert f"Total: {summary.total} token" in rendered
    assert "Sumber terbesar" in rendered
    for name, tokens in top:
        assert f"{name}: {tokens} token" in rendered




