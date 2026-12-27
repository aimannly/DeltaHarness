"""Textual Pilot and thread/lifecycle tests for Delta Cockpit (FR-32 stage 2)."""

from __future__ import annotations

import asyncio
import json
import sqlite3
import threading
import time
from pathlib import Path
from typing import Any

import httpx
import pytest
from textual.widgets import RichLog

from delta_harness.compiler.vault import LocalTokenVault
from delta_harness.config import load_config
from delta_harness.router import NineRouterClient
from delta_harness.tui import events as ev
from delta_harness.tui.app import CockpitApp

CONFIG_PATH = Path(__file__).resolve().parents[1] / "harness.config.json"
GHP = "ghp_" + "A1b2C3d4E5f6G7h8I9j0K1l2M3n4O5p6Q7r8"


def _json_response(model: str, content: str, *, tool_calls=None) -> httpx.Response:
    message: dict[str, Any] = {"role": "assistant", "content": content}
    if tool_calls:
        message["tool_calls"] = tool_calls
    return httpx.Response(
        200,
        json={
            "id": "tui-req",
            "model": model,
            "choices": [{"message": message, "finish_reason": "stop"}],
            "usage": {
                "prompt_tokens": 4000,
                "completion_tokens": 20,
                "prompt_tokens_details": {"cached_tokens": 800},
            },
        },
    )


def _make_client(
    tmp_path: Path, handler: Any, *, max_retries: int = 0
) -> NineRouterClient:
    return NineRouterClient(
        load_config(CONFIG_PATH),
        usage_db_path=tmp_path / "global_usage.db",
        vault=LocalTokenVault(
            include_repo_git_shas=False, include_lockfile_hashes=False
        ),
        transport=httpx.MockTransport(handler),
        retry_backoff_sec=0.0,
        max_retries=max_retries,
    )


def _find_texts(app: CockpitApp) -> str:
    chunks: list[str] = [entry.text for entry in app.state.transcript]
    chunks.append(str(app.query_one("#top-bar").render()))
    chunks.append(str(app.query_one("#rail-pane").render()))
    chunks.append(str(app.query_one("#inspector-pane").render()))
    chunks.append(str(app.query_one("#stream-live").render()))
    return "\n".join(chunks)


async def _wait_until(predicate: Any, pilot: Any, timeout: float = 8.0) -> None:
    loop = asyncio.get_running_loop()
    deadline = loop.time() + timeout
    while not predicate():
        if loop.time() >= deadline:
            raise AssertionError("timed out waiting for cockpit state")
        await pilot.pause(0.05)


def _make_app(
    tmp_path: Path,
    handler: Any,
    *,
    session_id: str,
    workspace: Path | None = None,
    max_retries: int = 0,
) -> CockpitApp:
    ws = workspace or (tmp_path / "ws")
    ws.mkdir(parents=True, exist_ok=True)
    return CockpitApp(
        config_path=CONFIG_PATH,
        workspace=ws,
        client=_make_client(tmp_path, handler, max_retries=max_retries),
        session_id=session_id,
        ledger_path=tmp_path / "ledger.db",
        usage_db_path=tmp_path / "usage.db",
    )


def test_pilot_full_turn_streaming_mock_transport_and_scrubbed_secret(
    tmp_path: Path,
) -> None:
    calls: list[dict[str, Any]] = []
    content = f"Jawaban stream sebelum {GHP} sesudah"

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        calls.append(body)
        return _json_response(body["model"], content)

    app = _make_app(tmp_path, handler, session_id="S-pilot-full")

    async def run() -> None:
        async with app.run_test(size=(120, 30)) as pilot:
            await _wait_until(
                lambda: app.state.session_id == "S-pilot-full", pilot
            )
            assert app.layout_tier == "wide"
            composer = app.query_one("#composer")
            composer.value = f"tolong cek {GHP}"
            await pilot.press("enter")
            await _wait_until(
                lambda: app.state.busy is False
                and any(e.kind == "assistant" for e in app.state.transcript)
                and app.state.usage_status == "exact",
                pilot,
            )
            await pilot.pause(0.2)
            assert app.last_error is None
            kinds = [entry.kind for entry in app.state.transcript]
            assert "user" in kinds
            assert "assistant" in kinds
            assistant = [e for e in app.state.transcript if e.kind == "assistant"][-1]
            assert "Jawaban stream" in assistant.text
            assert GHP not in assistant.text
            assert "[SEC_" in assistant.text
            dumped = _find_texts(app)
            assert "Jawaban stream" in dumped
            assert GHP not in dumped
            # prompt_tokens 4000 minus gateway buffer 2000 = 2000 input tokens
            assert app.state.context_tokens == 2000
            assert app.state.context_limit == 120_000
            assert app.state.cache_ratio == pytest.approx(0.4)
            assert app.state.session_cost_idr is not None
            assert app.state.busy is False
            assert app.state.connection == "ok"
            assert len(calls) == 1
            assert GHP not in json.dumps(calls[0], ensure_ascii=False)
            # /context and /usage are local (no extra LLM call).
            composer.value = "/context"
            await pilot.press("enter")
            await _wait_until(
                lambda: any(e.kind == "context" for e in app.state.transcript),
                pilot,
            )
            composer.value = "/usage 1"
            await pilot.press("enter")
            await _wait_until(
                lambda: any(e.kind == "usage" for e in app.state.transcript),
                pilot,
            )
            await pilot.pause(0.3)
            assert len(calls) == 1
            assert "Rincian konteks" in _find_texts(app)
            assert "Usage 1 hari" in _find_texts(app)
            # Inspector shows capsule/budget/receipt sections.
            inspector = _find_texts(app)
            assert "Kapsul" in inspector
            assert "File Ledger" in inspector
            assert "JIT Rules" in inspector
            composer.value = "/usage 999"
            await pilot.press("enter")
            await _wait_until(
                lambda: any(
                    "Format: /usage" in e.text for e in app.state.transcript
                ),
                pilot,
            )
            assert len(calls) == 1
            composer.value = "/exit"
            await pilot.press("enter")

    asyncio.run(run())
    assert app.worker is not None
    assert not app.worker._thread.is_alive()


def test_pilot_confirmation_always_denied_for_shell_and_protected_path(
    tmp_path: Path,
) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    (ws / ".env").write_text("DUMMY=1\n", encoding="utf-8")
    (ws / "AGENTS.md").write_text("KEEP_AGENTS\n", encoding="utf-8")
    marker = ws / "shell_should_not_run.txt"
    tool_calls = [
        {
            "id": "call-shell",
            "type": "function",
            "function": {
                "name": "shell",
                "arguments": json.dumps(
                    {
                        "command": (
                            f"New-Item -ItemType File -Path {marker.name} -Force"
                        )
                    }
                ),
            },
        },
        {
            "id": "call-protected",
            "type": "function",
            "function": {
                "name": "write_file",
                "arguments": json.dumps({"path": "AGENTS.md", "content": "CHANGED"}),
            },
        },
        {
            "id": "call-denied-env",
            "type": "function",
            "function": {
                "name": "write_file",
                "arguments": json.dumps({"path": ".env", "content": "HACKED=1"}),
            },
        },
    ]
    calls: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        calls.append(body)
        if len(calls) == 1:
            return _json_response(body["model"], "", tool_calls=tool_calls)
        return _json_response(body["model"], "selesai setelah ditolak")

    app = _make_app(tmp_path, handler, session_id="S-pilot-deny", workspace=ws)

    async def run() -> None:
        async with app.run_test(size=(100, 30)) as pilot:
            await _wait_until(
                lambda: app.state.session_id == "S-pilot-deny", pilot
            )
            assert app.layout_tier == "compact"
            composer = app.query_one("#composer")
            composer.value = "jalankan shell dan tulis file terproteksi"
            await pilot.press("enter")
            await _wait_until(
                lambda: app.state.busy is False
                and len(calls) >= 2
                and any(
                    e.kind == "assistant" and "selesai" in e.text
                    for e in app.state.transcript
                ),
                pilot,
            )
            await pilot.pause(0.2)
            assert not marker.exists()
            assert (ws / "AGENTS.md").read_text(encoding="utf-8") == "KEEP_AGENTS\n"
            assert (ws / ".env").read_text(encoding="utf-8") == "DUMMY=1\n"
            results = [
                e for e in app._processed_events if isinstance(e, ev.ToolResultEvent)
            ]
            assert len(results) == 3
            assert all(result.ok is False for result in results)
            joined = "\n".join(result.text.text.lower() for result in results)
            assert joined.count("confirmation") >= 2
            assert "denied" in joined
            # Second LLM request carries tool error results, not approvals.
            assert len(calls) == 2
            tool_messages = [
                m for m in calls[1]["messages"] if m.get("role") == "tool"
            ]
            assert len(tool_messages) == 3
            assert "confirmation_denied" in tool_messages[0]["content"].lower()
            assert "confirmation_denied" in tool_messages[1]["content"].lower()
            assert "path_denied" in tool_messages[2]["content"].lower()

    asyncio.run(run())


def test_pilot_retry_event_renders_scrubbed_once(tmp_path: Path) -> None:
    calls: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        calls.append(body)
        if len(calls) == 1:
            return httpx.Response(503, json={"error": "busy " + GHP})
        return _json_response(body["model"], "jawaban setelah retry")

    app = _make_app(
        tmp_path, handler, session_id="S-pilot-retry", max_retries=1
    )

    async def run() -> None:
        async with app.run_test(size=(120, 30)) as pilot:
            await _wait_until(
                lambda: app.state.session_id == "S-pilot-retry", pilot
            )
            composer = app.query_one("#composer")
            composer.value = "retry dong"
            await pilot.press("enter")
            await _wait_until(
                lambda: app.state.busy is False
                and any(
                    "jawaban setelah retry" in e.text
                    for e in app.state.transcript
                ),
                pilot,
            )
            await pilot.pause(0.2)
            rendered = _find_texts(app)
            retry_events = [
                e
                for e in app._processed_events
                if isinstance(e, ev.RouterAttemptEvent)
            ]
            assert any(e.attempt == 2 for e in retry_events)
            assert "Router retry" in rendered
            assert "503" in rendered
            assert GHP not in rendered
            assert len(calls) == 2

    asyncio.run(run())


def test_pilot_layout_switches_when_resized(tmp_path: Path) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        return _json_response(body["model"], "ok")

    app = _make_app(tmp_path, handler, session_id="S-pilot-resize")

    async def run() -> None:
        async with app.run_test(size=(120, 30)) as pilot:
            await _wait_until(
                lambda: app.state.session_id == "S-pilot-resize", pilot
            )
            assert app.layout_tier == "wide"
            await pilot.resize_terminal(80, 24)
            await pilot.pause(0.2)
            assert app.layout_tier == "compact"
            assert app.query_one("#inspector-pane").display is False
            await pilot.resize_terminal(70, 24)
            await pilot.pause(0.2)
            assert app.layout_tier == "minimal"
            assert app.query_one("#rail-pane").display is False
            await pilot.resize_terminal(130, 30)
            await pilot.pause(0.2)
            assert app.layout_tier == "wide"
            assert app.query_one("#inspector-pane").display is True
            assert app.query_one("#rail-pane").display is True

    asyncio.run(run())


@pytest.mark.parametrize(
    ("size", "tier"),
    [
        ((120, 30), "wide"),
        ((119, 30), "compact"),
        ((80, 24), "compact"),
        ((79, 24), "minimal"),
    ],
)
def test_pilot_layout_tiers_by_terminal_width(
    tmp_path: Path, size: tuple[int, int], tier: str
) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        return _json_response(body["model"], "ok")

    app = _make_app(tmp_path, handler, session_id=f"S-pilot-{tier}")

    async def run() -> None:
        async with app.run_test(size=size) as pilot:
            await _wait_until(
                lambda: app.state.session_id == f"S-pilot-{tier}", pilot
            )
            assert app.layout_tier == tier
            rail = app.query_one("#rail-pane")
            inspector = app.query_one("#inspector-pane")
            strip = app.query_one("#rail-strip")
            if tier == "wide":
                assert rail.display is True
                assert inspector.display is True
                assert strip.display is False
            elif tier == "compact":
                assert rail.display is False
                assert strip.display is True
                assert inspector.display is False
            else:
                assert rail.display is False
                assert strip.display is False
                assert inspector.display is False
                assert app.query_one("#composer").display is True

    asyncio.run(run())


def test_pilot_split_secret_across_stream_chunks_never_rendered(
    tmp_path: Path,
) -> None:
    parts = [f"awal {GHP[:10]}", f"{GHP[10:22]}", f"{GHP[22:]} akhir"]

    class MockStream(httpx.AsyncByteStream):
        async def __aiter__(self):
            for part in parts:
                payload = {
                    "id": "stream-1",
                    "choices": [{"index": 0, "delta": {"content": part}}],
                }
                yield f"data: {json.dumps(payload)}\n\n".encode("utf-8")
            yield b"data: [DONE]\n\n"

        async def aclose(self) -> None:
            return None

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            stream=MockStream(),
        )

    app = _make_app(tmp_path, handler, session_id="S-pilot-stream")

    async def run() -> None:
        async with app.run_test(size=(120, 30)) as pilot:
            await _wait_until(
                lambda: app.state.session_id == "S-pilot-stream", pilot
            )
            composer = app.query_one("#composer")
            composer.value = "stream"
            await pilot.press("enter")
            await _wait_until(
                lambda: app.state.busy is False
                and any(e.kind == "assistant" for e in app.state.transcript),
                pilot,
            )
            await pilot.pause(0.2)
            dumped = _find_texts(app)
            assert GHP not in dumped
            assert GHP[:10] not in dumped
            assert GHP[10:22] not in dumped
            assert "awal" in dumped and "akhir" in dumped
            assert "[SEC_" in dumped

    asyncio.run(run())


def test_pilot_renders_rich_markup_literally(tmp_path: Path) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        return _json_response(body["model"], "[bold red]not markup[/bold red]")

    app = _make_app(tmp_path, handler, session_id="S-pilot-markup")

    async def run() -> None:
        async with app.run_test(size=(120, 30)) as pilot:
            await _wait_until(
                lambda: app.state.session_id == "S-pilot-markup", pilot
            )
            composer = app.query_one("#composer")
            composer.value = "[red]user[/red] markup"
            await pilot.press("enter")
            await _wait_until(
                lambda: app.state.busy is False
                and any(e.kind == "assistant" for e in app.state.transcript),
                pilot,
            )
            rendered = _find_texts(app)
            assert "[bold red]not markup[/bold red]" in rendered
            assert "[red]user[/red] markup" in rendered

    asyncio.run(run())


def test_pilot_worker_thread_is_single_owner_and_shuts_down(tmp_path: Path) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        return _json_response(body["model"], "ok")

    app = _make_app(tmp_path, handler, session_id="S-pilot-owner")

    async def run() -> None:
        async with app.run_test(size=(120, 30)) as pilot:
            await _wait_until(
                lambda: app.state.session_id == "S-pilot-owner", pilot
            )
            assert app.worker is not None
            assert app.worker.session is not None
            owner_thread = app.worker._thread
            assert owner_thread is not threading.current_thread()
            assert owner_thread.name == "delta-cockpit-session"
            snapshot = app.worker.snapshot()
            assert isinstance(snapshot, ev.InspectionSnapshotEvent)

    asyncio.run(run())
    assert app.worker is not None
    assert not app.worker._thread.is_alive()


def test_pilot_large_stream_buffer_stays_bounded(tmp_path: Path) -> None:
    class BigStream(httpx.AsyncByteStream):
        async def __aiter__(self):
            for index in range(600):
                payload = {
                    "id": "big",
                    "choices": [
                        {
                            "index": 0,
                            "delta": {
                                "content": f"blok-{index:04d} " + "x" * 100
                            },
                        }
                    ],
                }
                yield f"data: {json.dumps(payload)}\n\n".encode("utf-8")
            yield b"data: [DONE]\n\n"

        async def aclose(self) -> None:
            return None

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            stream=BigStream(),
        )

    app = _make_app(tmp_path, handler, session_id="S-pilot-big")
    app.MAX_STREAM_BUFFER_CHARS = 2_000

    async def run() -> None:
        async with app.run_test(size=(120, 30)) as pilot:
            await _wait_until(
                lambda: app.state.session_id == "S-pilot-big", pilot
            )
            composer = app.query_one("#composer")
            composer.value = "stream besar"
            await pilot.press("enter")
            await _wait_until(
                lambda: app.state.busy is False
                and any(e.kind == "assistant" for e in app.state.transcript),
                pilot,
            )
            await pilot.pause(0.2)
            assert len(app._stream_buffer) <= 2_000
            assistant = [
                e for e in app.state.transcript if e.kind == "assistant"
            ][-1]
            assert len(assistant.text) <= app.state.max_transcript_chars
            assert "blok-0599" in assistant.text

    asyncio.run(run())


def test_cli_help_lists_tui_command_and_noninteractive_paths_unchanged() -> None:
    from typer.testing import CliRunner

    from delta_harness.cli import app

    runner = CliRunner()
    result = runner.invoke(app, ["--help"])
    assert result.exit_code == 0
    assert "tui" in result.output
    for token in ("--model", "--config", "--prompt", "--non-interactive", "status", "info"):
        assert token in result.output


def test_cli_tui_command_launches_cockpit_with_options(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from typer.testing import CliRunner

    import delta_harness.cli as cli_mod

    captured: dict[str, Any] = {}

    def fake_run_tui(**kwargs: Any) -> None:
        captured.update(kwargs)

    class FakeTuiModule:
        TuiUnavailableError = RuntimeError
        run_tui = staticmethod(fake_run_tui)
        __name__ = "delta_harness.tui.app"

    monkeypatch.setattr(cli_mod, "tui_app_mod", FakeTuiModule)
    runner = CliRunner()
    result = runner.invoke(
        cli_mod.app,
        ["tui", "--config", str(CONFIG_PATH), "--model", "custom/model", "--session", "S-tui-cli"],
    )
    assert result.exit_code == 0, result.output
    assert captured["model_override"] == "custom/model"
    assert captured["session_id"] == "S-tui-cli"
    assert Path(captured["config_path"]).resolve() == CONFIG_PATH.resolve()


def test_cli_tui_command_reports_missing_extra(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from typer.testing import CliRunner

    import delta_harness.cli as cli_mod

    monkeypatch.setattr(cli_mod, "tui_app_mod", None)
    runner = CliRunner()
    result = runner.invoke(cli_mod.app, ["tui"])
    assert result.exit_code == 1
    assert "tui" in result.output.lower()
    assert "uv sync --extra tui" in result.output


def test_run_tui_raises_clear_error_when_textual_is_missing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import builtins

    import delta_harness.tui.app as app_mod

    real_import = builtins.__import__

    def fake_import(name: str, *args: Any, **kwargs: Any) -> Any:
        if name == "textual" or name.startswith("textual."):
            raise ImportError("No module named 'textual'")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", fake_import)
    with pytest.raises(app_mod.TuiUnavailableError, match="extra opsional"):
        app_mod.run_tui(config_path=CONFIG_PATH)


def test_cockpit_worker_denies_confirmations_explicitly() -> None:
    from delta_harness.tui.app import _deny_confirm

    assert _deny_confirm("Shell command requires manual confirmation") is False


def _make_app_with_client(
    tmp_path: Path, client: Any, *, session_id: str
) -> CockpitApp:
    ws = tmp_path / "ws"
    ws.mkdir(parents=True, exist_ok=True)
    return CockpitApp(
        config_path=CONFIG_PATH,
        workspace=ws,
        client=client,
        session_id=session_id,
        ledger_path=tmp_path / "ledger.db",
        usage_db_path=tmp_path / "usage.db",
    )


class _SlowClient:
    """Async client that blocks until its request task is cancelled."""

    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []
        self.started = threading.Event()
        self.cancelled = threading.Event()
        self.close_calls = 0

    async def chat(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        self.started.set()
        try:
            await asyncio.sleep(5.0)
        except asyncio.CancelledError:
            self.cancelled.set()
            raise
        raise AssertionError("slow request unexpectedly completed")

    async def aclose(self) -> None:
        self.close_calls += 1


@pytest.mark.parametrize("size", [(70, 24), (140, 30)])
def test_pilot_transcript_wraps_long_lines_at_70_and_140_columns(
    tmp_path: Path, size: tuple[int, int]
) -> None:
    long_line = "LONGSTART-" + "abcdefghij" * 40 + "-LONGEND"
    session_id = f"S-pilot-wrap-{size[0]}"

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        return _json_response(body["model"], long_line)

    app = _make_app(tmp_path, handler, session_id=session_id)

    async def run() -> None:
        async with app.run_test(size=size) as pilot:
            await _wait_until(lambda: app.state.session_id == session_id, pilot)
            transcript = app.query_one("#transcript-pane", RichLog)
            assert transcript.wrap is True
            assert transcript.min_width == 1
            composer = app.query_one("#composer")
            composer.value = "baris panjang"
            await pilot.press("enter")
            await _wait_until(
                lambda: app.state.busy is False
                and any(
                    e.kind == "assistant" and "LONGSTART" in e.text
                    for e in app.state.transcript
                ),
                pilot,
            )
            await pilot.pause(0.2)
            transcript = app.query_one("#transcript-pane", RichLog)
            rendered = [strip.text for strip in transcript.lines]
            assert any("LONGSTART" in line for line in rendered)
            assert any("LONGEND" in line for line in rendered)
            content_width = transcript.scrollable_content_region.width
            assert content_width > 0
            assert max(strip.cell_length for strip in transcript.lines) <= content_width
            assert len([line for line in rendered if "abcdefghij" in line]) > 1

    asyncio.run(run())


def test_pilot_unknown_slash_command_not_sent_to_model(tmp_path: Path) -> None:
    calls: list[dict[str, Any]] = []
    session_id = "S-pilot-unknown-cmd"

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        calls.append(body)
        return _json_response(body["model"], "jawaban untuk path")

    app = _make_app(tmp_path, handler, session_id=session_id)

    async def run() -> None:
        async with app.run_test(size=(120, 30)) as pilot:
            await _wait_until(lambda: app.state.session_id == session_id, pilot)
            composer = app.query_one("#composer")
            composer.value = "/tidak-ada argumen"
            await pilot.press("enter")
            await _wait_until(
                lambda: any(
                    "perintah tidak dikenal" in e.text
                    for e in app.state.transcript
                ),
                pilot,
            )
            await pilot.pause(0.2)
            assert calls == []
            composer.value = "/etc/hosts isinya apa?"
            await pilot.press("enter")
            await _wait_until(
                lambda: app.state.busy is False
                and any(
                    e.kind == "assistant" and "jawaban untuk path" in e.text
                    for e in app.state.transcript
                ),
                pilot,
            )
            await pilot.pause(0.2)
            assert len(calls) == 1
            user_messages = [
                message.get("content")
                for message in calls[0]["messages"]
                if message.get("role") == "user"
            ]
            assert any(
                "/etc/hosts isinya apa?" in str(content)
                for content in user_messages
            )
            composer.value = "/exit"
            await pilot.press("enter")

    asyncio.run(run())


def test_pilot_exit_during_request_cancels_worker_and_closes_session(
    tmp_path: Path,
) -> None:
    slow = _SlowClient()
    session_id = "S-pilot-cancel-exit"
    app = _make_app_with_client(tmp_path, slow, session_id=session_id)

    async def run() -> None:
        async with app.run_test(size=(120, 30)) as pilot:
            await _wait_until(lambda: app.state.session_id == session_id, pilot)
            composer = app.query_one("#composer")
            composer.value = "tolong kerjakan"
            await pilot.press("enter")
            await _wait_until(lambda: slow.started.is_set(), pilot)
            assert app.state.busy is True
            started = time.monotonic()
            composer.value = "/exit"
            await pilot.press("enter")
            await _wait_until(
                lambda: app.worker is not None
                and not app.worker._thread.is_alive(),
                pilot,
                timeout=1.9,
            )
            elapsed = time.monotonic() - started
            assert elapsed < 2.0
            assert slow.cancelled.is_set()
            assert slow.close_calls == 0
            conn = sqlite3.connect(tmp_path / "ledger.db")
            try:
                session_status = conn.execute(
                    "SELECT status FROM sessions WHERE session_id = ?",
                    (session_id,),
                ).fetchone()[0]
                task_statuses = [
                    row[0]
                    for row in conn.execute(
                        "SELECT status FROM tasks WHERE session_id = ?",
                        (session_id,),
                    ).fetchall()
                ]
            finally:
                conn.close()
            assert session_status == "completed"
            assert "cancelled" in task_statuses

    asyncio.run(run())
    assert app.worker is not None
    assert not app.worker._thread.is_alive()


def test_pilot_ctrl_c_during_request_cancels_worker_and_closes_session(
    tmp_path: Path,
) -> None:
    slow = _SlowClient()
    session_id = "S-pilot-cancel-ctrlc"
    app = _make_app_with_client(tmp_path, slow, session_id=session_id)

    async def run() -> None:
        async with app.run_test(size=(120, 30)) as pilot:
            await _wait_until(lambda: app.state.session_id == session_id, pilot)
            composer = app.query_one("#composer")
            composer.value = "tolong kerjakan"
            await pilot.press("enter")
            await _wait_until(lambda: slow.started.is_set(), pilot)
            assert app.state.busy is True
            started = time.monotonic()
            await pilot.press("ctrl+c")
            await _wait_until(
                lambda: app.worker is not None
                and not app.worker._thread.is_alive(),
                pilot,
                timeout=1.9,
            )
            elapsed = time.monotonic() - started
            assert elapsed < 2.0
            assert slow.cancelled.is_set()
            assert slow.close_calls == 0
            conn = sqlite3.connect(tmp_path / "ledger.db")
            try:
                session_status = conn.execute(
                    "SELECT status FROM sessions WHERE session_id = ?",
                    (session_id,),
                ).fetchone()[0]
                task_statuses = [
                    row[0]
                    for row in conn.execute(
                        "SELECT status FROM tasks WHERE session_id = ?",
                        (session_id,),
                    ).fetchall()
                ]
            finally:
                conn.close()
            assert session_status == "completed"
            assert "cancelled" in task_statuses

    asyncio.run(run())
    assert app.worker is not None
    assert not app.worker._thread.is_alive()


