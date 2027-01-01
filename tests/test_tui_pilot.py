"""Textual Pilot and thread/lifecycle tests for Delta Cockpit (FR-32 stage 2)."""

from __future__ import annotations

import asyncio
import json
import os
import re
import sqlite3
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import httpx
import pytest
from textual.widgets import Button, RichLog, Static

from delta_harness.compiler.vault import LocalTokenVault
from delta_harness.config import load_config
from delta_harness.router import NineRouterClient, UsageMetrics
from delta_harness.tui import events as ev
from delta_harness.tui import palette as palette_mod
from delta_harness.tui import render
from delta_harness.tui.app import CockpitApp, CommandOverlayModal

CONFIG_PATH = Path(__file__).resolve().parent / "fixtures" / "harness.config.json"
GHP = "ghp_" + "A1b2C3d4E5f6G7h8I9j0K1l2M3n4O5p6Q7r8"


def _shell_touch(name: str) -> str:
    if os.name == "nt":
        return f"New-Item -ItemType File -Path {name} -Force"
    return f"touch {name}"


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
    chunks.append(str(app.query_one("#transcript-footer").render()))
    chunks.append(str(app.query_one("#composer-hint").render()))
    transcript = app.query_one("#transcript-pane", RichLog)
    chunks.extend(strip.text for strip in transcript.lines)
    return "\n".join(chunks)


async def _wait_until(predicate: Any, pilot: Any, timeout: float = 8.0) -> None:
    loop = asyncio.get_running_loop()
    deadline = loop.time() + timeout
    while not predicate():
        if loop.time() >= deadline:
            raise AssertionError("timed out waiting for cockpit state")
        await pilot.pause(0.05)


async def _click_transcript_needle(
    app: CockpitApp, pilot: Any, needle: str
) -> None:
    from textual.widgets import RichLog

    transcript = app.query_one("#transcript-pane", RichLog)
    lines = [strip.text for strip in transcript.lines]
    index = next(
        (line_no for line_no, text in enumerate(lines) if needle in text),
        None,
    )
    assert index is not None, f"{needle!r} not found in transcript"
    height = int(transcript.content_region.height or 1)
    if index < transcript.scroll_y or index >= transcript.scroll_y + height:
        transcript.scroll_to(y=max(0, index - 2), animate=False)
        await pilot.pause(0.05)
    offset_y = max(0, int(index - int(transcript.scroll_y)))
    await pilot.click("#transcript-pane", offset=(2, offset_y))
    await pilot.pause(0.1)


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
            # Provider-reported usage is kept separately (4000 - 2000 buffer),
            # while status-bar and inspector context totals are synced from the
            # same capsule+schema snapshot.
            assert app.state.input_tokens == 2000
            assert app.state.context_tokens == app.state.inspector_total_tokens
            assert app.state.context_tokens > 0
            assert app.state.context_limit == 120_000
            assert app.state.cache_ratio == pytest.approx(0.4)
            assert app.state.session_cost_idr is not None
            assert app.state.busy is False
            assert app.state.connection == "ok"
            assert len(calls) == 1
            assert GHP not in json.dumps(calls[0], ensure_ascii=False)
            # /context and /usage are local (no extra LLM call) and open the
            # centered CommandOverlayModal layer instead of the chat transcript.
            composer.value = "/context"
            await pilot.press("enter")
            await _wait_until(
                lambda: any(e.kind == "context" for e in app.state.transcript),
                pilot,
            )
            await _wait_until(
                lambda: isinstance(app.screen, CommandOverlayModal), pilot
            )
            assert "Kapasitas Kapsul" in str(
                app.screen.query_one("#overlay-body").render()
            )
            await pilot.press("escape")
            await _wait_until(
                lambda: not isinstance(app.screen, CommandOverlayModal), pilot
            )
            composer.focus()
            composer.value = "/usage 1"
            await pilot.press("enter")
            await _wait_until(
                lambda: any(e.kind == "usage" for e in app.state.transcript),
                pilot,
            )
            await _wait_until(
                lambda: isinstance(app.screen, CommandOverlayModal), pilot
            )
            await pilot.press("q")
            await _wait_until(
                lambda: not isinstance(app.screen, CommandOverlayModal), pilot
            )
            composer.focus()
            await pilot.pause(0.3)
            assert len(calls) == 1
            assert "Rincian konteks" in _find_texts(app)
            assert "Usage 1 hari" in _find_texts(app)
            # Inspector shows capsule/budget/receipt sections.
            inspector = _find_texts(app)
            assert "Kapsul" in inspector
            assert "ESGL 3-LAYER CAPSULE" in inspector
            assert "FILE LEDGER" in inspector
            assert "JIT RULES ACTIVE" in inspector
            composer.value = "/usage 999"
            await pilot.press("enter")
            await _wait_until(
                lambda: "Format: /usage" in app.state.notice_text,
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
            # Two manual-confirmation modals appear (shell + AGENTS.md); both
            # default to Tolak and Escape denies without executing anything.
            for _ in range(2):
                await _wait_until(lambda: app._active_modal is not None, pilot)
                await _wait_until(lambda: app._modal_modal_ready, pilot)
                await pilot.pause(0.05)
                modal = app._active_modal
                await pilot.press("escape")
                await _wait_until(lambda: app._active_modal is not modal, pilot)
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
            top_bar = app.query_one("#top-bar")
            status_bar = app.query_one("#status-bar")
            rail = app.query_one("#rail-pane")
            assert app.layout_tier == "wide"
            assert rail.display is False
            assert app.query_one("#inspector-pane").display is False
            assert "\n" not in str(top_bar.render())
            assert len(str(status_bar.render()).splitlines()) == 1
            await pilot.resize_terminal(80, 24)
            await pilot.pause(0.2)
            assert app.layout_tier == "compact"
            assert app.query_one("#inspector-pane").display is False
            assert app.query_one("#rail-strip").display is False
            assert top_bar.size.height == 1
            assert status_bar.size.height == 1
            compact_top = str(top_bar.render())
            assert len(compact_top.splitlines()) == 1
            assert "Δ DeltaHarness" in compact_top
            assert "●" not in compact_top
            assert "EXEC" not in compact_top
            compact_strip = " ".join(
                str(app.query_one(sel).render())
                for sel in (
                    "#composer-lane-pill",
                    "#composer-model-pill",
                    "#composer-provider-pill",
                )
            )
            assert "9router" in compact_strip
            assert "BUILD" in compact_strip
            compact_status = str(status_bar.render())
            assert len(compact_status.splitlines()) == 1
            assert "ctx " in compact_status
            await pilot.resize_terminal(70, 24)
            await pilot.pause(0.2)
            assert app.layout_tier == "minimal"
            assert app.query_one("#rail-pane").display is False
            assert app.query_one("#rail-strip").display is False
            assert len(str(top_bar.render()).splitlines()) == 1
            assert "Δ DeltaHarness" in str(top_bar.render())
            assert len(str(status_bar.render()).splitlines()) == 1
            await pilot.resize_terminal(130, 30)
            await pilot.pause(0.2)
            assert app.layout_tier == "wide"
            assert app.query_one("#inspector-pane").display is False
            assert app.query_one("#rail-pane").display is False
            assert top_bar.region.height == 2
            assert top_bar.size.height == 1
            assert status_bar.region.height == 1
            assert status_bar.size.height == 1
            assert "\n" not in str(top_bar.render())
            assert len(str(status_bar.render()).splitlines()) == 1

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
            assert rail.display is False
            assert inspector.display is False
            assert strip.display is False
            assert app.query_one("#composer").display is True
            assert "\n" not in str(app.query_one("#top-bar").render())
            assert len(str(app.query_one("#status-bar").render()).splitlines()) == 1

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


def _find_modal_text(modal: Any) -> str:
    chunks: list[str] = []
    for selector in (
        "#confirm-header",
        "#confirm-detail",
        "#confirm-meta",
    ):
        try:
            widget = modal.query_one(selector, Static)
        except Exception:
            continue
        chunks.append(str(widget.render()))
    return "\n".join(chunks)


def test_pilot_shell_modal_full_long_command_meta_and_default_enter_denies(
    tmp_path: Path,
) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    marker = ws / "should_not_run.txt"
    tail = "LONG-COMMAND-TAIL-END-98765"
    command = (
        f"New-Item -ItemType File -Path {marker.name} -Force; "
        f"Write-Output '" + ("x" * 400) + f"'; Write-Output '{tail}'"
    )
    tool_calls = [
        {
            "id": "call-long-shell",
            "type": "function",
            "function": {
                "name": "shell",
                "arguments": json.dumps({"command": command, "timeout_sec": 75}),
            },
        }
    ]
    calls: list[dict[str, Any]] = []
    session_id = "S-pilot-shell-modal"

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        calls.append(body)
        if len(calls) == 1:
            return _json_response(body["model"], "", tool_calls=tool_calls)
        return _json_response(body["model"], "selesai setelah tolak")

    app = _make_app(tmp_path, handler, session_id=session_id, workspace=ws)

    async def run() -> None:
        async with app.run_test(size=(110, 30)) as pilot:
            await _wait_until(lambda: app.state.session_id == session_id, pilot)
            composer = app.query_one("#composer")
            composer.value = "jalankan perintah panjang"
            await pilot.press("enter")
            await _wait_until(lambda: app._active_modal is not None, pilot)
            await _wait_until(lambda: app._modal_modal_ready, pilot)
            await pilot.pause(0.05)
            modal = app._active_modal
            assert modal.request.kind == "shell"
            assert modal.request.timeout_sec == 75
            assert str(modal.request.cwd) == str(ws.resolve())
            modal_text = _find_modal_text(modal)
            assert "Konfirmasi Perintah Shell" in modal_text
            assert "default: TOLAK" in modal_text
            assert "tanpa sandbox OS" in modal_text
            assert f"cwd={ws.resolve()}" in modal_text
            assert "timeout: 75s" in modal_text
            # The full long command is rendered (not truncated) and scrollable.
            assert tail in modal_text
            assert modal.request.command.endswith(f"Write-Output '{tail}'")
            assert "Path tersentuh" not in modal_text
            detail_widget = modal.query_one("#confirm-detail", Static)
            assert str(detail_widget.render()) == modal.request.command
            assert modal.query_one("#confirm-scroll").display is True
            # Default focus is Tolak; an immediate Enter must deny.
            deny = modal.query_one("#confirm-deny", Button)
            assert modal.focused is deny
            assert deny.label is not None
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
            results = [
                e
                for e in app._processed_events
                if isinstance(e, ev.ToolResultEvent)
            ]
            assert len(results) == 1
            assert results[0].ok is False
            assert "confirmation_denied" in results[0].text.text

    asyncio.run(run())


def test_pilot_shell_allow_once_runs_exactly_one_call_and_prompts_again(
    tmp_path: Path,
) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    marker_one = ws / "first.txt"
    marker_two = ws / "second.txt"
    tool_calls = [
        {
            "id": "call-shell-1",
            "type": "function",
            "function": {
                "name": "shell",
                "arguments": json.dumps(
                    {"command": _shell_touch(marker_one.name)}
                ),
            },
        },
        {
            "id": "call-shell-2",
            "type": "function",
            "function": {
                "name": "shell",
                "arguments": json.dumps(
                    {"command": _shell_touch(marker_two.name)}
                ),
            },
        },
    ]
    calls: list[dict[str, Any]] = []
    session_id = "S-pilot-shell-allow-once"

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        calls.append(body)
        if len(calls) == 1:
            return _json_response(body["model"], "", tool_calls=tool_calls)
        return _json_response(body["model"], "selesai izin sekali")

    app = _make_app(tmp_path, handler, session_id=session_id, workspace=ws)

    async def run() -> None:
        async with app.run_test(size=(110, 30)) as pilot:
            await _wait_until(lambda: app.state.session_id == session_id, pilot)
            composer = app.query_one("#composer")
            composer.value = "dua perintah shell"
            await pilot.press("enter")
            await _wait_until(lambda: app._active_modal is not None, pilot)
            await _wait_until(lambda: app._modal_modal_ready, pilot)
            await pilot.pause(0.05)
            first_modal = app._active_modal
            assert marker_one.name in first_modal.request.command
            assert "Vault:" not in _find_modal_text(first_modal)
            allow = first_modal.query_one("#confirm-allow", Button)
            await pilot.click(allow)
            # The first call runs, then the second call prompts again (no
            # blanket or cached permission).
            await _wait_until(
                lambda: app._active_modal is not None
                and app._active_modal is not first_modal,
                pilot,
            )
            await _wait_until(lambda: app._modal_modal_ready, pilot)
            await pilot.pause(0.05)
            second_modal = app._active_modal
            assert marker_two.name in second_modal.request.command
            assert marker_one.exists()
            assert not marker_two.exists()
            await pilot.click(second_modal.query_one("#confirm-deny", Button))
            await _wait_until(
                lambda: app.state.busy is False
                and len(calls) >= 2
                and any(
                    e.kind == "assistant" and "selesai izin sekali" in e.text
                    for e in app.state.transcript
                ),
                pilot,
            )
            await pilot.pause(0.2)
            assert marker_one.exists()
            assert not marker_two.exists()
            results = [
                e
                for e in app._processed_events
                if isinstance(e, ev.ToolResultEvent)
            ]
            assert [r.ok for r in results] == [True, False]
            assert "confirmation_denied" in results[1].text.text

    asyncio.run(run())


def test_pilot_shell_unsafe_control_character_rejected_without_modal_or_run(
    tmp_path: Path,
) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    marker = ws / "unsafe_should_not_run.txt"
    tool_calls = [
        {
            "id": "call-shell-unsafe",
            "type": "function",
            "function": {
                "name": "shell",
                "arguments": json.dumps(
                    {"command": _shell_touch(marker.name) + "\r"}
                ),
            },
        }
    ]
    calls: list[dict[str, Any]] = []
    session_id = "S-pilot-shell-unsafe"

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        calls.append(body)
        if len(calls) == 1:
            return _json_response(body["model"], "", tool_calls=tool_calls)
        return _json_response(body["model"], "selesai setelah perintah ditolak")

    app = _make_app(tmp_path, handler, session_id=session_id, workspace=ws)

    async def run() -> None:
        async with app.run_test(size=(110, 30)) as pilot:
            await _wait_until(lambda: app.state.session_id == session_id, pilot)
            composer = app.query_one("#composer")
            composer.value = "jalankan perintah tidak aman"
            await pilot.press("enter")
            await _wait_until(
                lambda: app.state.busy is False
                and len(calls) >= 2
                and any(
                    e.kind == "assistant"
                    and "selesai setelah perintah ditolak" in e.text
                    for e in app.state.transcript
                ),
                pilot,
            )
            await pilot.pause(0.2)
            assert app._active_modal is None
            assert not marker.exists()
            results = [
                e
                for e in app._processed_events
                if isinstance(e, ev.ToolResultEvent)
            ]
            assert len(results) == 1
            assert results[0].ok is False
            assert "unsafe_command" in results[0].text.text

    asyncio.run(run())


def test_pilot_protected_path_modal_allows_one_write_and_denies_default(
    tmp_path: Path,
) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    agents = ws / "AGENTS.md"
    agents.write_text("KEEP_AGENTS\n", encoding="utf-8")
    tool_calls = [
        {
            "id": "call-agents",
            "type": "function",
            "function": {
                "name": "write_file",
                "arguments": json.dumps(
                    {"path": "AGENTS.md", "content": "UPDATED_AGENTS\n"}
                ),
            },
        }
    ]
    calls: list[dict[str, Any]] = []
    session_id = "S-pilot-path-modal"

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        calls.append(body)
        if len(calls) == 1:
            return _json_response(body["model"], "", tool_calls=tool_calls)
        return _json_response(body["model"], "selesai path")

    app = _make_app(tmp_path, handler, session_id=session_id, workspace=ws)

    async def run() -> None:
        async with app.run_test(size=(110, 30)) as pilot:
            await _wait_until(lambda: app.state.session_id == session_id, pilot)
            composer = app.query_one("#composer")
            composer.value = "tulis AGENTS.md"
            await pilot.press("enter")
            await _wait_until(lambda: app._active_modal is not None, pilot)
            await _wait_until(lambda: app._modal_modal_ready, pilot)
            await pilot.pause(0.05)
            modal = app._active_modal
            assert modal.request.kind == "protected_path"
            modal_text = _find_modal_text(modal)
            assert "Konfirmasi Penulisan Path Terproteksi" in modal_text
            assert "default: TOLAK" in modal_text
            assert "AGENTS.md" in modal_text
            assert "write" in modal_text.lower()
            assert modal.focused is modal.query_one("#confirm-deny", Button)
            await pilot.click(modal.query_one("#confirm-allow", Button))
            await _wait_until(
                lambda: app.state.busy is False
                and len(calls) >= 2
                and any(
                    e.kind == "assistant" and "selesai path" in e.text
                    for e in app.state.transcript
                ),
                pilot,
            )
            await pilot.pause(0.2)
            assert agents.read_text(encoding="utf-8") == "UPDATED_AGENTS\n"
            results = [
                e
                for e in app._processed_events
                if isinstance(e, ev.ToolResultEvent)
            ]
            assert len(results) == 1
            assert results[0].ok is True

    asyncio.run(run())


@pytest.mark.parametrize("exit_mode", ["ctrl_c", "exit_command", "unmount"])
def test_pilot_exit_while_confirmation_modal_open_denies_without_hanging(
    tmp_path: Path, exit_mode: str
) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    marker = ws / "exit_should_not_run.txt"
    tool_calls = [
        {
            "id": "call-exit-shell",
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
        }
    ]
    calls: list[dict[str, Any]] = []
    session_id = f"S-pilot-exit-modal-{exit_mode}"

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        calls.append(body)
        if len(calls) == 1:
            return _json_response(body["model"], "", tool_calls=tool_calls)
        return _json_response(body["model"], "tidak dipanggil")

    app = _make_app(tmp_path, handler, session_id=session_id, workspace=ws)

    async def run() -> None:
        async with app.run_test(size=(110, 30)) as pilot:
            await _wait_until(lambda: app.state.session_id == session_id, pilot)
            composer = app.query_one("#composer")
            composer.value = "shell lalu keluar"
            await pilot.press("enter")
            await _wait_until(lambda: app._active_modal is not None, pilot)
            await _wait_until(lambda: app._modal_modal_ready, pilot)
            await pilot.pause(0.05)
            started = time.monotonic()
            if exit_mode == "ctrl_c":
                await pilot.press("ctrl+c")
            elif exit_mode == "exit_command":
                app.submit_composer_text("/exit")
            else:
                await app.workers.wait_for_complete()
                app._shutdown_worker()
            await _wait_until(
                lambda: app.worker is not None
                and not app.worker._thread.is_alive(),
                pilot,
                timeout=1.9,
            )
            assert time.monotonic() - started < 2.0
            assert not marker.exists()

    asyncio.run(run())
    assert app.worker is not None
    assert not app.worker._thread.is_alive()


def test_pilot_confirmation_ui_error_fails_closed_deny(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    marker = ws / "ui_error_should_not_run.txt"
    tool_calls = [
        {
            "id": "call-ui-error",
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
        }
    ]
    calls: list[dict[str, Any]] = []
    session_id = "S-pilot-ui-error"

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        calls.append(body)
        if len(calls) == 1:
            return _json_response(body["model"], "", tool_calls=tool_calls)
        return _json_response(body["model"], "selesai ui error")

    app = _make_app(tmp_path, handler, session_id=session_id, workspace=ws)

    async def run() -> None:
        async with app.run_test(size=(110, 30)) as pilot:
            await _wait_until(lambda: app.state.session_id == session_id, pilot)

            def boom() -> None:
                raise RuntimeError("ui modal exploded")

            monkeypatch.setattr(app, "_show_next_confirmation", boom)
            composer = app.query_one("#composer")
            composer.value = "shell dengan UI rusak"
            await pilot.press("enter")
            await _wait_until(
                lambda: app.state.busy is False
                and len(calls) >= 2
                and any(
                    e.kind == "assistant" and "selesai ui error" in e.text
                    for e in app.state.transcript
                ),
                pilot,
            )
            await pilot.pause(0.2)
            assert not marker.exists()
            results = [
                e
                for e in app._processed_events
                if isinstance(e, ev.ToolResultEvent)
            ]
            assert len(results) == 1
            assert results[0].ok is False
            assert "confirmation_denied" in results[0].text.text

    asyncio.run(run())


def test_pilot_plan_card_approve_revise_cancel_and_disabled_after_status_change(
    tmp_path: Path,
) -> None:
    plan_one = (
        "PLAN-01\n"
        "Tujuan: ubah target\n"
        "Target files: app.py\n"
        "Langkah:\n1. edit target\n"
        "Risiko: rendah"
    )
    plan_two = (
        "PLAN-02\n"
        "Tujuan: ubah target kedua\n"
        "Target files: app.py\n"
        "Langkah:\n1. edit lagi\n"
        "Risiko: rendah"
    )
    calls: list[dict[str, Any]] = []
    session_id = "S-pilot-plan-card"

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        calls.append(body)
        if len(calls) == 1:
            return _json_response(body["model"], plan_one)
        if len(calls) == 2:
            return _json_response(body["model"], "executor selesai")
        if len(calls) == 3:
            return _json_response(body["model"], plan_two)
        return _json_response(body["model"], "tidak dipanggil")

    app = _make_app(tmp_path, handler, session_id=session_id)

    async def run() -> None:
        async with app.run_test(size=(130, 34)) as pilot:
            await _wait_until(lambda: app.state.session_id == session_id, pilot)
            composer = app.query_one("#composer")
            composer.value = "/plan ubah target"
            await pilot.press("enter")
            await _wait_until(
                lambda: app.state.plan_id == "PLAN-01"
                and app.state.plan_status == "draft"
                and app.state.busy is False,
                pilot,
            )
            await pilot.pause(0.2)
            rendered = "\n".join(
                strip.text
                for strip in app.query_one(
                    "#transcript-pane", RichLog
                ).lines
            )
            assert "PLAN-01" in rendered
            assert "DRAFT" in rendered
            assert "MENUNGGU APPROVAL" in rendered
            # Plan body renders once in the transcript; action labels live only
            # on the dedicated PlanCard buttons (not duplicated in the block).
            assert rendered.count("Tujuan: ubah target") == 1
            assert rendered.count("PLAN-01  ·  v1") == 1
            assert "Approve (/build)" not in rendered
            assert "Revisi (/revise)" not in rendered
            assert "Batal (/cancel)" not in rendered
            card = app.query_one("#plan-card")
            approve = card.query_one("#plan-approve", Button)
            revise = card.query_one("#plan-revise", Button)
            cancel = card.query_one("#plan-cancel", Button)
            assert "Approve (/build)" in str(approve.label)
            assert "Revisi (/revise)" in str(revise.label)
            assert "Batal (/cancel)" in str(cancel.label)
            assert approve.disabled is False
            assert cancel.disabled is False
            await pilot.click(approve)
            await _wait_until(
                lambda: app.state.plan_status == "completed"
                and app.state.busy is False
                and len(calls) == 2
                and any(
                    e.kind == "assistant" and "executor selesai" in e.text
                    for e in app.state.transcript
                ),
                pilot,
            )
            await pilot.pause(0.2)
            assert approve.disabled is True
            assert revise.disabled is True
            assert cancel.disabled is True
            assert len(calls) == 2

            # A new plan arrives as draft; Revisi prepares /revise and Batal
            # cancels without calling the executor.
            composer.value = "/plan ubah target kedua"
            await pilot.press("enter")
            await _wait_until(
                lambda: app.state.plan_id == "PLAN-02"
                and app.state.plan_status == "draft"
                and app.state.busy is False,
                pilot,
            )
            await pilot.pause(0.2)
            card = app.query_one("#plan-card")
            approve = card.query_one("#plan-approve", Button)
            revise = card.query_one("#plan-revise", Button)
            cancel = card.query_one("#plan-cancel", Button)
            assert approve.disabled is False
            await pilot.click(revise)
            await pilot.pause(0.05)
            assert composer.text == "/revise "
            await pilot.click(cancel)
            await _wait_until(
                lambda: app.state.plan_status == "cancelled"
                and app.state.busy is False,
                pilot,
            )
            await pilot.pause(0.2)
            assert len(calls) == 3
            assert approve.disabled is True
            assert revise.disabled is True
            assert cancel.disabled is True

    asyncio.run(run())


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


def test_pilot_multiline_composer_shift_enter_and_ctrl_j_submit(
    tmp_path: Path,
) -> None:
    calls: list[dict[str, Any]] = []
    session_id = "S-pilot-multiline"

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        calls.append(body)
        return _json_response(body["model"], "diterima")

    app = _make_app(tmp_path, handler, session_id=session_id)

    async def run() -> None:
        async with app.run_test(size=(120, 30)) as pilot:
            await _wait_until(lambda: app.state.session_id == session_id, pilot)
            composer = app.query_one("#composer")
            composer.focus()
            composer.value = "baris satu"
            await pilot.press("shift+enter")
            await pilot.press(
                "b", "a", "r", "i", "s", "space", "d", "u", "a"
            )
            await pilot.press("ctrl+j")
            await pilot.press(
                "b", "a", "r", "i", "s", "space", "t", "i", "g", "a"
            )
            assert composer.text == "baris satu\nbaris dua\nbaris tiga"
            assert composer.value == composer.text
            assert calls == []
            await pilot.press("enter")
            await _wait_until(
                lambda: app.state.busy is False
                and any(
                    e.kind == "assistant" and "diterima" in e.text
                    for e in app.state.transcript
                ),
                pilot,
            )
            await pilot.pause(0.2)
            assert composer.text == ""
            assert len(calls) == 1
            user_messages = [
                str(message.get("content"))
                for message in calls[0]["messages"]
                if message.get("role") == "user"
            ]
            assert any(
                "baris satu\nbaris dua\nbaris tiga" in content
                for content in user_messages
            )
            transcript = app.query_one("#transcript-pane", RichLog)
            rendered = "\n".join(strip.text for strip in transcript.lines)
            assert "baris satu" in rendered
            assert "baris dua" in rendered
            assert "baris tiga" in rendered
            composer.value = "/exit"
            await pilot.press("enter")

    asyncio.run(run())


def test_pilot_palette_slash_filter_complete_ctrl_p_and_escape(
    tmp_path: Path,
) -> None:
    calls: list[dict[str, Any]] = []
    session_id = "S-pilot-palette"

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        calls.append(body)
        return _json_response(body["model"], "tidak dipanggil")

    app = _make_app(tmp_path, handler, session_id=session_id)

    async def run() -> None:
        async with app.run_test(size=(120, 30)) as pilot:
            await _wait_until(lambda: app.state.session_id == session_id, pilot)
            composer = app.query_one("#composer")
            palette_widget = app.query_one("#palette")
            composer.focus()
            await pilot.press("slash")
            await pilot.pause(0.05)
            assert app.palette_visible is True
            assert palette_widget.has_class("palette-open")
            assert [c.name for c in app.palette_items] == list(
                palette_mod.command_names()
            )
            assert "/context" in str(palette_widget.render())
            assert "/planner" in str(palette_widget.render())
            assert "SLASH COMMANDS" in str(palette_widget.render())
            assert "▸ /context" in str(palette_widget.render())
            assert "... 11 perintah berikutnya" in str(palette_widget.render())
            # All listed commands are real commands (unique, start with '/').
            assert len(palette_mod.COMMANDS) == 19
            assert all(c.name.startswith("/") for c in app.palette_items)
            await pilot.press("c", "o")
            await pilot.pause(0.05)
            assert composer.text == "/co"
            assert app.palette_query == "co"
            assert [c.name for c in app.palette_items] == [
                "/context",
                "/connect",
                "/mode",
                "/exit",
            ]
            assert app.palette_index == 0
            await pilot.press("enter")
            await pilot.pause(0.05)
            assert composer.text == "/context"
            assert app.palette_visible is False
            assert palette_widget.has_class("palette-open") is False
            assert calls == []
            await pilot.press("enter")
            await _wait_until(
                lambda: any(e.kind == "context" for e in app.state.transcript),
                pilot,
            )
            await _wait_until(
                lambda: isinstance(app.screen, CommandOverlayModal), pilot
            )
            await pilot.press("escape")
            await _wait_until(
                lambda: not isinstance(app.screen, CommandOverlayModal), pilot
            )
            composer.focus()
            assert calls == []
            # Ctrl+P opens the full palette even with an empty composer.
            await pilot.press("ctrl+p")
            await pilot.pause(0.05)
            assert app.palette_visible is True
            assert len(app.palette_items) == 19
            assert "... 11 perintah berikutnya" in str(palette_widget.render())
            await pilot.press("down")
            await pilot.pause(0.05)
            assert app.palette_index == 1
            await pilot.press("escape")
            await pilot.pause(0.05)
            assert app.palette_visible is False
            assert app.palette_index == 0
            assert composer.text == ""
            # Tab completes the selected command and closes the palette.
            await pilot.press("ctrl+p")
            await pilot.pause(0.05)
            for _ in range(7):
                await pilot.press("down")
            await pilot.pause(0.05)
            assert app.palette_items[app.palette_index].name == "/revise"
            await pilot.press("tab")
            await pilot.pause(0.05)
            assert composer.text == "/revise "
            assert app.palette_visible is False
            composer.value = "/exit"
            await pilot.press("enter")

    asyncio.run(run())


def test_pilot_inspector_tabs_toggle_click_and_responsive_overlay(
    tmp_path: Path,
) -> None:
    session_id = "S-pilot-inspector"

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        return _json_response(body["model"], "ok")

    app = _make_app(tmp_path, handler, session_id=session_id)

    async def run() -> None:
        async with app.run_test(size=(120, 30)) as pilot:
            await _wait_until(lambda: app.state.session_id == session_id, pilot)
            inspector = app.query_one("#inspector-pane")
            transcript_box = app.query_one("#transcript-box")
            workspace = app.query_one("#workspace")
            assert app.layout_tier == "wide"
            assert inspector.display is False
            await pilot.press("ctrl+b")
            await pilot.pause(0.1)
            assert inspector.display is True
            assert inspector.region.width == 28
            assert workspace.has_class("inspector-hidden") is False
            assert app._inspector_wide_open is True
            await pilot.press("ctrl+b")
            await pilot.pause(0.1)
            assert inspector.display is False
            assert workspace.has_class("inspector-hidden") is True
            assert app._inspector_wide_open is False
            await pilot.press("ctrl+b")
            await pilot.pause(0.1)
            assert inspector.display is True
            assert workspace.has_class("inspector-hidden") is False
            for key, tab, marker in (
                ("ctrl+2", "Ledger", "FILE LEDGER"),
                ("ctrl+3", "Receipts", "RECEIPTS"),
                ("ctrl+4", "Usage", "USAGE"),
                ("ctrl+1", "Kapsul", "ESGL 3-LAYER CAPSULE"),
            ):
                await pilot.press(key)
                await pilot.pause(0.05)
                assert app.inspector_tab == tab
                assert inspector.display is True
                assert marker in str(inspector.render())
            # Click the Ledger tab chip on the single compact tab row.
            await pilot.click("#inspector-tab-ledger")
            await pilot.pause(0.15)
            assert app.inspector_tab == "Ledger"
            # Compact: inspector is an overlay over the transcript.
            await pilot.resize_terminal(100, 24)
            await pilot.pause(0.2)
            assert app.layout_tier == "compact"
            assert inspector.display is False
            assert transcript_box.display is True
            assert workspace.has_class("inspector-overlay") is False
            await pilot.press("ctrl+2")
            await pilot.pause(0.1)
            assert app.inspector_tab == "Ledger"
            assert inspector.display is True
            assert transcript_box.display is False
            assert workspace.has_class("inspector-overlay") is True
            await pilot.press("ctrl+b")
            await pilot.pause(0.1)
            assert inspector.display is False
            assert transcript_box.display is True
            assert workspace.has_class("inspector-overlay") is False
            # Minimal: overlay works, and resizing tiers resets it.
            await pilot.resize_terminal(70, 24)
            await pilot.pause(0.2)
            assert app.layout_tier == "minimal"
            assert app.query_one("#rail-pane").display is False
            assert app.query_one("#rail-strip").display is False
            await pilot.press("ctrl+1")
            await pilot.pause(0.1)
            assert inspector.display is True
            assert transcript_box.display is False
            await pilot.press("ctrl+3")
            await pilot.pause(0.1)
            assert app.inspector_tab == "Receipts"
            await pilot.resize_terminal(130, 30)
            await pilot.pause(0.2)
            assert app.layout_tier == "wide"
            assert inspector.display is True
            assert transcript_box.display is True
            assert app.query_one("#rail-pane").display is False
            assert workspace.has_class("inspector-overlay") is False
            assert workspace.has_class("inspector-hidden") is False
            composer = app.query_one("#composer")
            composer.value = "/exit"
            await pilot.press("enter")

    asyncio.run(run())


class _SlowThenFastClient:
    """First request blocks until cancelled; later requests answer instantly."""

    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []
        self.started = threading.Event()
        self.cancelled = threading.Event()
        self.close_calls = 0

    async def chat(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        if len(self.calls) == 1:
            self.started.set()
            try:
                await asyncio.sleep(5.0)
            except asyncio.CancelledError:
                self.cancelled.set()
                raise
            raise AssertionError("slow request unexpectedly completed")
        usage = UsageMetrics(
            input_tokens=4000,
            cached_tokens=800,
            cache_write_tokens=0,
            output_tokens=20,
            usage_status="exact",
            t_miss=3200,
        )
        return SimpleNamespace(
            content="jawaban cepat", tool_calls=None, usage=usage
        )

    async def aclose(self) -> None:
        self.close_calls += 1


def test_pilot_escape_cancels_turn_shows_spinner_and_accepts_next_prompt(
    tmp_path: Path,
) -> None:
    client = _SlowThenFastClient()
    session_id = "S-pilot-cancel-esc"
    app = _make_app_with_client(tmp_path, client, session_id=session_id)

    async def run() -> None:
        async with app.run_test(size=(120, 30)) as pilot:
            await _wait_until(lambda: app.state.session_id == session_id, pilot)
            composer = app.query_one("#composer")
            composer.value = "lambat"
            await pilot.press("enter")
            await _wait_until(lambda: client.started.is_set(), pilot)
            assert app.state.busy is True
            frames = {app._spinner_frame()}
            for _ in range(5):
                await pilot.pause(0.12)
                frames.add(app._spinner_frame())
            assert len(frames) >= 2
            assert app.state.busy is True
            status = str(app.query_one("#status-bar").render())
            assert "bekerja" in status
            assert "Esc batalkan" in status
            match = re.search(r"bekerja (\d+\.\d)s", status)
            assert match is not None
            assert float(match.group(1)) >= 0.2
            await pilot.press("escape")
            await _wait_until(
                lambda: app.state.busy is False
                and any(
                    "dibatalkan oleh pengguna" in e.text
                    for e in app.state.transcript
                ),
                pilot,
            )
            await pilot.pause(0.2)
            assert client.cancelled.is_set()
            assert len(client.calls) == 1
            assert client.close_calls == 0
            assert app.worker is not None
            assert app.worker._thread.is_alive()
            assert app.state.last_failed is True
            assert app.state.last_turn_ok is False
            assert app.state.turn_status[1] is False
            finished_status = str(app.query_one("#status-bar").render())
            assert "ctx " in finished_status
            assert "S-pilot-cancel-esc" in finished_status
            assert "bekerja" not in finished_status
            assert "Esc batalkan" not in finished_status
            footer = str(app.query_one("#transcript-footer").render())
            assert "menunggu perintah berikutnya" not in footer
            assert "□" not in footer
            assert "cache prefix" in footer
            transcript = app.query_one("#transcript-pane", RichLog)
            rendered = "\n".join(strip.text for strip in transcript.lines)
            assert "Turn dibatalkan oleh pengguna (Esc)." in rendered
            # The worker keeps accepting prompts after the cancellation.
            composer.value = "cepat"
            await pilot.press("enter")
            await _wait_until(
                lambda: app.state.busy is False
                and 2 in app.state.turn_status
                and any(
                    e.kind == "assistant" and "jawaban cepat" in e.text
                    for e in app.state.transcript
                ),
                pilot,
            )
            await pilot.pause(0.3)
            assert len(client.calls) == 2
            assert client.close_calls == 0
            assert app.state.last_failed is False
            assert app.state.turn_status[2] is True
            assistants = [
                e.text for e in app.state.transcript if e.kind == "assistant"
            ]
            assert assistants == ["jawaban cepat"]
            assert any(
                e.kind == "report" and "Ringkasan tugas" in e.title
                for e in app.state.transcript
            )
            rendered = "\n".join(
                strip.text
                for strip in app.query_one(
                    "#transcript-pane", RichLog
                ).lines
            )
            assert rendered.count("jawaban cepat") == 1
            composer.value = "/exit"
            await pilot.press("enter")

    asyncio.run(run())
    assert app.worker is not None
    assert not app.worker._thread.is_alive()


def test_pilot_path_denied_and_patch_diff_render_clearly(
    tmp_path: Path,
) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    (ws / "mod.py").write_text(
        "def add(a, b):\n    return a + b\n", encoding="utf-8"
    )
    tool_calls = [
        {
            "id": "call-path",
            "type": "function",
            "function": {
                "name": "write_file",
                "arguments": json.dumps(
                    {"path": "../escape.txt", "content": "x"}
                ),
            },
        },
        {
            "id": "call-patch",
            "type": "function",
            "function": {
                "name": "patch_symbol",
                "arguments": json.dumps(
                    {
                        "path": "mod.py",
                        "symbol_name": "add",
                        "new_code_or_diff": (
                            "def add(a, b):\n    return a * b\n"
                        ),
                    }
                ),
            },
        },
    ]
    calls: list[dict[str, Any]] = []
    session_id = "S-pilot-path-diff"

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        calls.append(body)
        if len(calls) == 1:
            return _json_response(body["model"], "", tool_calls=tool_calls)
        return _json_response(body["model"], "selesai cek")

    app = _make_app(
        tmp_path, handler, session_id=session_id, workspace=ws
    )

    async def run() -> None:
        async with app.run_test(size=(140, 30)) as pilot:
            await _wait_until(lambda: app.state.session_id == session_id, pilot)
            composer = app.query_one("#composer")
            composer.value = "cek path dan patch"
            await pilot.press("enter")
            await _wait_until(
                lambda: app.state.busy is False
                and len(calls) >= 2
                and any(
                    e.kind == "assistant" and "selesai cek" in e.text
                    for e in app.state.transcript
                ),
                pilot,
            )
            await pilot.pause(0.2)
            assert len(calls) == 2
            assert not (tmp_path / "escape.txt").exists()
            assert "a * b" in (ws / "mod.py").read_text(encoding="utf-8")
            tool_messages = {
                message.get("tool_call_id"): str(message.get("content"))
                for message in calls[1]["messages"]
                if message.get("role") == "tool"
            }
            assert "path_denied" in tool_messages["call-path"]
            assert "patched mod.py::add" in tool_messages["call-patch"]
            assert app.state.path_denied_count == 1
            results = [
                e
                for e in app.state.transcript
                if e.kind == "tool_result"
            ]
            by_tool = {entry.tool_name: entry for entry in results}
            assert by_tool["write_file"].error_code == "path_denied"
            assert by_tool["write_file"].ok is False
            assert by_tool["patch_symbol"].ok is True
            rendered = "\n".join(
                strip.text
                for strip in app.query_one(
                    "#transcript-pane", RichLog
                ).lines
            )
            assert "path_denied" in rendered
            assert "Path ditolak" in rendered
            assert "write_file (../escape.txt)" in rendered
            assert "patch_symbol (mod.py, add)" in rendered
            assert "AST ok" in rendered
            assert "output" not in rendered
            assert "- return a + b" not in rendered
            assert "+ return a * b" not in rendered
            # Raw tool-call JSON and the old verbose result header are gone.
            assert "[tool call read_zoom]" not in rendered
            assert '"new_code_or_diff"' not in rendered
            # Clicking the compact patch chip opens the full output/diff modal.
            from delta_harness.tui.app import CommandOverlayModal

            await _click_transcript_needle(app, pilot, "patch_symbol (mod.py, add)")
            await _wait_until(
                lambda: isinstance(app.screen, CommandOverlayModal), pilot
            )
            modal_body = str(
                app.screen.query_one("#overlay-body", Static).render()
            )
            assert "Output" in modal_body
            assert "- return a + b" in modal_body
            assert "+ return a * b" in modal_body
            await pilot.press("escape")
            await _wait_until(
                lambda: not isinstance(app.screen, CommandOverlayModal), pilot
            )
            composer = app.query_one("#composer")
            composer.focus()
            timeline = str(app.query_one("#rail-pane").render())
            assert "path_denied" in timeline
            assert "patch" in timeline
            assert "├─ " in timeline or "└─ " in timeline
            status = str(app.query_one("#status-bar").render())
            assert "ctx " in status
            assert "cache" in status
            assert "est " in status
            assert "vault " in status
            composer.value = "/exit"
            await pilot.press("enter")

    asyncio.run(run())


def test_pilot_planner_switch_updates_top_bar_badge(tmp_path: Path) -> None:
    calls: list[dict[str, Any]] = []
    session_id = "S-pilot-planner"

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        calls.append(body)
        return _json_response(body["model"], "tidak dipanggil")

    app = _make_app(tmp_path, handler, session_id=session_id)

    async def run() -> None:
        async with app.run_test(size=(120, 30)) as pilot:
            await _wait_until(lambda: app.state.session_id == session_id, pilot)
            top_bar = app.query_one("#top-bar")
            lane_pill = app.query_one("#composer-lane-pill")
            composer = app.query_one("#composer")
            assert "BUILD" in str(lane_pill.render())
            assert "EXEC" not in str(top_bar.render())
            assert app.state.lane == "executor"
            composer.value = "/planner"
            await pilot.press("enter")
            await _wait_until(
                lambda: app.state.lane == "planner"
                and "PLAN" in str(lane_pill.render()),
                pilot,
            )
            await pilot.pause(0.1)
            assert "Lane Planner aktif" in app.state.notice_text
            assert calls == []
            composer.value = "/executor"
            await pilot.press("enter")
            await _wait_until(
                lambda: app.state.lane == "executor"
                and "BUILD" in str(lane_pill.render()),
                pilot,
            )
            await pilot.pause(0.1)
            assert "Lane Executor aktif" in app.state.notice_text
            assert calls == []
            composer.value = "/exit"
            await pilot.press("enter")

    asyncio.run(run())




def test_pilot_design_layout_geometry_composer_and_footer(tmp_path: Path) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        return _json_response(body["model"], "ok")

    app = _make_app(tmp_path, handler, session_id="S-pilot-geometry")

    async def run() -> None:
        async with app.run_test(size=(134, 34)) as pilot:
            await _wait_until(
                lambda: app.state.session_id == "S-pilot-geometry", pilot
            )
            await pilot.pause(0.2)
            top_bar = app.query_one("#top-bar")
            transcript = app.query_one("#transcript-pane", RichLog)
            footer = app.query_one("#transcript-footer")
            inspector = app.query_one("#inspector-pane")
            composer_wrap = app.query_one("#composer-wrap")
            composer_prompt = app.query_one("#composer-prompt")
            composer = app.query_one("#composer")
            mascot = app.query_one("#composer-mascot")
            hint = app.query_one("#composer-hint")
            status_bar = app.query_one("#status-bar")
            workspace = app.query_one("#workspace")
            hero = app.query_one("#hero")

            assert top_bar.region.height == 2
            assert top_bar.size.height == 1
            top_text = str(top_bar.render())
            assert "Δ DeltaHarness" in top_text
            assert "v0.5" in top_text
            assert "EXEC" not in top_text
            assert "●" not in top_text
            assert "9router" not in top_text
            assert "\n" not in top_text

            assert app.query_one("#rail-pane").display is False
            assert inspector.display is False
            transcript_box = app.query_one("#transcript-box")
            assert transcript_box.region.width == 134
            assert hero.display is True
            assert "DeltaHarness" in str(hero.render())
            assert transcript.content_region.x == 2
            assert transcript.content_region.width == 126
            assert footer.region.width == 134
            assert footer.content_region.width == 130
            footer_text = str(footer.render())
            assert "menunggu perintah berikutnya" not in footer_text
            assert "□" not in footer_text
            assert "cache prefix" in footer_text

            # Composer-wrap is inset 2 columns with round border, prompt ›,
            # composer, right-side thinking button + 4-line mascot, bottom
            # strip [BUILD] model/provider.
            assert composer_wrap.region.x == 2
            assert composer_wrap.region.width == 130
            assert composer_wrap.region.height >= 6
            assert str(composer_prompt.render()).strip() == "›"
            assert composer.region.width > 40
            assert composer.display is True
            assert mascot.display is True
            mascot_text = str(mascot.render())
            assert len(mascot_text.splitlines()) == 4
            assert any(glyph in mascot_text for glyph in ("●", "▐", "▼"))
            hint_text = str(hint.render())
            assert hint_text == ""
            strip = app.query_one("#composer-strip")
            strip_text = " ".join(
                str(widget.render())
                for widget in (
                    app.query_one("#composer-lane-pill"),
                    app.query_one("#composer-model-pill"),
                    app.query_one("#composer-provider-pill"),
                )
            )
            assert "BUILD" in strip_text
            assert "test-executor" in strip_text
            assert "9router" in strip_text
            thinking = app.query_one("#composer-thinking")
            assert "✦" in str(thinking.render())
            assert thinking.region.x < mascot.region.x
            assert mascot.region.width >= 10
            assert mascot.region.height == 4

            assert status_bar.region.y == 33
            assert status_bar.region.height == 1
            assert status_bar.content_region.x == 2
            status_text = str(status_bar.render())
            assert "ctx " in status_text
            assert "cache" in status_text
            assert "est " in status_text
            assert "vault " in status_text
            assert "S-pilot-geometry" in status_text
            assert "⚙ Settings" in status_text
            settings_pill = app.query_one("#status-settings")
            assert settings_pill.region.x + settings_pill.region.width >= 132

            # Ctrl+B opens the slim inspector (width 28) and shrinks transcript.
            await pilot.press("ctrl+b")
            await pilot.pause(0.1)
            assert inspector.display is True
            assert inspector.region.width == 28
            assert workspace.has_class("inspector-hidden") is False
            assert app.query_one("#transcript-box").region.width == 106
            await pilot.press("ctrl+b")
            await pilot.pause(0.1)
            assert inspector.display is False
            assert app.query_one("#transcript-box").region.width == 134

            composer.value = "/exit"
            await pilot.press("enter")

    asyncio.run(run())


def test_pilot_combined_tool_card_and_receipt_card_dedupe(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    (ws / "mod.py").write_text(
        "def add(a, b):\n    return a + b\n", encoding="utf-8"
    )
    (ws / "big.py").write_text(
        "".join(f"value_{index} = {index}\n" for index in range(400)),
        encoding="utf-8",
    )
    tool_calls = [
        [
            {
                "id": "call-zoom",
                "type": "function",
                "function": {
                    "name": "read_zoom",
                    "arguments": json.dumps(
                        {"path": "mod.py", "level": "L2", "symbol": "add"}
                    ),
                },
            }
        ],
        [
            {
                "id": "call-big",
                "type": "function",
                "function": {
                    "name": "read_zoom",
                    "arguments": json.dumps({"path": "big.py", "level": "L3"}),
                },
            }
        ],
    ]
    calls: list[dict[str, Any]] = []
    session_id = "S-pilot-receipt-card"

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        calls.append(body)
        if len(calls) <= len(tool_calls):
            return _json_response(
                body["model"], "", tool_calls=tool_calls[len(calls) - 1]
            )
        return _json_response(body["model"], "selesai")

    app = _make_app(tmp_path, handler, session_id=session_id, workspace=ws)

    async def run() -> None:
        async with app.run_test(size=(140, 34)) as pilot:
            await _wait_until(lambda: app.state.session_id == session_id, pilot)
            composer = app.query_one("#composer")
            composer.value = "cek mod.py dan big.py"
            await pilot.press("enter")
            await _wait_until(
                lambda: app.state.busy is False
                and len(calls) >= 3
                and any(
                    e.kind == "assistant" and "selesai" in e.text
                    for e in app.state.transcript
                ),
                pilot,
            )
            await pilot.pause(0.2)
            transcript = app.query_one("#transcript-pane", RichLog)
            rendered = "\n".join(strip.text for strip in transcript.lines)

            # Combined read_zoom tool card: arguments + result metadata once.
            assert "● read_zoom (mod.py, level=L2, symbol=add)" in rendered
            assert "tok" in rendered
            assert rendered.count("read_zoom (mod.py") == 1
            assert '{"path"' not in rendered
            # A large read_zoom result is a receipt pointer, so it renders as
            # one blue receipt card and the follow-up ReceiptEvent is deduped.
            assert "[RCPT-" in rendered
            assert rendered.count("[RCPT-01]") == 1
            assert rendered.count("► [RCPT-") == 1
            assert "[RCPT-01] read_zoom" in rendered.replace("\n", " ") or (
                "read_zoom" in rendered and "big.py" in rendered
            )
            assert "exit:0" in rendered.replace(" ", "")
            assert "raw:" not in rendered
            assert "tier0:" not in rendered
            assert rendered.count("read_zoom (big.py") == 0
            assert "selesai" in rendered
            # Clicking the compact receipt chip opens full receipt details.
            from delta_harness.tui.app import CommandOverlayModal

            await _click_transcript_needle(app, pilot, "► [RCPT-01]")
            await _wait_until(
                lambda: isinstance(app.screen, CommandOverlayModal), pilot
            )
            receipt_body = str(
                app.screen.query_one("#overlay-body", Static).render()
            )
            assert "[RCPT-01]" in receipt_body
            assert "raw" in receipt_body
            await pilot.press("escape")
            await _wait_until(
                lambda: not isinstance(app.screen, CommandOverlayModal), pilot
            )
            composer = app.query_one("#composer")
            composer.focus()

            receipts = [entry for entry in app.state.rail if entry.kind == "receipt"]
            assert len(receipts) == 1
            inspector = str(app.query_one("#inspector-pane").render())
            assert "RECEIPTS      1 receipt" in inspector

            composer.value = "/exit"
            await pilot.press("enter")

    asyncio.run(run())
