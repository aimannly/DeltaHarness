"""Read-only Delta Cockpit Textual app (FR-32 stage 2).

The app owns a dedicated worker thread that creates, uses and closes exactly
one :class:`HarnessSession`.  All session work (including SQLite access)
stays on that thread; events are queued through a thread-safe adapter and
rendered on the UI thread.  Confirmation requests are always denied in this
stage.
"""

from __future__ import annotations

import asyncio
import queue
import threading
from pathlib import Path
from typing import Any, Callable

from rich.text import Text

from delta_harness.compiler.vault import LocalTokenVault, ScrubbedText
from delta_harness.config import load_config
from delta_harness.slash_commands import parse_slash_command
from delta_harness.tui import adapter as tui_adapter
from delta_harness.tui import events as ev
from delta_harness.tui.state import CockpitState, reduce_event

__all__ = ["CockpitApp", "TuiUnavailableError", "run_tui"]

_USAGE_DAYS = (1, 7, 14, 30)


class TuiUnavailableError(RuntimeError):
    """Raised when the optional ``tui`` dependency is not installed."""


def _import_textual() -> Any:
    try:
        import textual  # noqa: F401
    except Exception as exc:  # pragma: no cover - depends on optional extra
        raise TuiUnavailableError(
            "Delta Cockpit TUI membutuhkan extra opsional 'tui'. "
            "Jalankan `uv sync --extra tui` (atau `pip install -e .[tui]`) "
            "lalu coba lagi."
        ) from exc
    return textual


try:  # Textual is an optional dependency.
    import textual  # noqa: F401
    from textual.app import App, ComposeResult
    from textual.containers import Container, Horizontal
    from textual.css.query import NoMatches
    from textual.widgets import Input, RichLog, Static

    _TEXTUAL_AVAILABLE = True
except Exception:  # pragma: no cover - exercised only without the extra
    App = object  # type: ignore[assignment,misc]
    ComposeResult = Any  # type: ignore[misc,assignment]
    Container = object  # type: ignore[assignment,misc]
    Horizontal = object  # type: ignore[assignment,misc]
    Input = object  # type: ignore[assignment,misc]
    RichLog = object  # type: ignore[assignment,misc]
    Static = object  # type: ignore[assignment,misc]
    NoMatches = LookupError  # type: ignore[assignment,misc]
    _TEXTUAL_AVAILABLE = False


def _scrub(vault: LocalTokenVault, text: Any) -> ScrubbedText:
    if isinstance(text, ScrubbedText):
        return text
    return vault.scrub(str(text))


def _parse_usage_days(text: str) -> int | None:
    parts = text.split()
    days = 1
    if len(parts) > 1:
        raw = parts[1].removesuffix("d")
        try:
            days = int(raw)
        except ValueError:
            return None
    if days not in _USAGE_DAYS:
        return None
    return days


def _has_invalid_usage_suffix(text: str) -> bool:
    parts = text.split()
    if len(parts) > 2:
        return True
    if len(parts) == 2 and _parse_usage_days(text) is None:
        return True
    return False


def _safe_console() -> Any:
    from io import StringIO

    from rich.console import Console

    return Console(
        file=StringIO(),
        width=200,
        force_terminal=False,
        color_system=None,
        markup=False,
        highlight=False,
        soft_wrap=True,
    )


def _deny_confirm(_prompt: str) -> bool:
    return False


class _SessionWorker:
    """Own one HarnessSession on a dedicated thread for its whole lifetime."""

    def __init__(
        self,
        *,
        config_path: Path,
        workspace: Path | None,
        model_override: str | None,
        session_id: str | None,
        client: Any | None,
        adapter: tui_adapter.EventAdapter,
        ledger_path: Path | None = None,
        usage_db_path: Path | None = None,
    ) -> None:
        self.config_path = Path(config_path).resolve()
        self.workspace = workspace
        self.model_override = model_override
        self.session_id = session_id
        self.client = client
        self.adapter = adapter
        self.ledger_path = ledger_path
        self.usage_db_path = usage_db_path

        self._requests: queue.SimpleQueue[tuple[str, Any]] = queue.SimpleQueue()
        self._ready = threading.Event()
        self._startup_error: str | None = None
        self._thread = threading.Thread(
            target=self._run, name="delta-cockpit-session", daemon=True
        )
        self.session: Any | None = None
        self._loop: asyncio.AbstractEventLoop | None = None
        self._wake_event: asyncio.Event | None = None
        self._current_task: asyncio.Task[Any] | None = None
        self._closing = False

    def start(self) -> None:
        self._thread.start()
        self._ready.wait(timeout=30.0)

    @property
    def startup_error(self) -> str | None:
        return self._startup_error

    def _run(self) -> None:
        from delta_harness.cli import HarnessSession

        try:
            cfg = load_config(self.config_path)
            self.session = HarnessSession(
                config=cfg,
                config_path=self.config_path,
                workspace=self.workspace or self.config_path.parent,
                model_override=self.model_override,
                client=self.client,
                console=_safe_console(),
                confirm_fn=_deny_confirm,
                interactive=False,
                session_id=self.session_id,
                ledger_path=self.ledger_path,
                usage_db_path=self.usage_db_path,
                stream=True,
                event_hook=self.adapter,
            )
        except Exception as exc:
            self._startup_error = str(exc)
            self._ready.set()
            return
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        self._loop = loop
        self._wake_event = asyncio.Event()
        self._ready.set()
        try:
            loop.run_until_complete(self._processor())
        finally:
            try:
                if self.session is not None:
                    self.session.close()
            except Exception:
                pass
            self.session = None
            try:
                loop.close()
            except Exception:
                pass
            self._loop = None

    async def _processor(self) -> None:
        """Single consumer for all session work, running on the worker loop."""
        assert self._wake_event is not None
        while not self._closing:
            while not self._closing:
                try:
                    kind, payload = self._requests.get_nowait()
                except queue.Empty:
                    break
                if kind == "call":
                    fn, result = payload
                    try:
                        result.put((True, fn()))
                    except BaseException as exc:
                        result.put((False, exc))
                elif kind == "prompt":
                    await self._run_active(self._process_prompt(payload))
                elif kind == "command":
                    await self._run_active(self._process_command(payload))
                elif kind == "snapshot":
                    self._emit_snapshot()
            if self._closing:
                break
            self._wake_event.clear()
            if self._closing:
                break
            if not self._requests.empty():
                continue
            try:
                await asyncio.wait_for(self._wake_event.wait(), timeout=0.1)
            except asyncio.TimeoutError:
                pass

    def _emit_snapshot(self) -> None:
        session = self.session
        if session is None:
            return
        try:
            self.adapter(tui_adapter.collect_inspector_snapshot(session))
        except Exception:
            pass

    def _emit_session_error(self, message: str) -> None:
        session = self.session
        if session is None:
            return
        try:
            session._emit_warning_event(
                f"session error: {message}",
                source="session",
                level="error",
            )
        except Exception:
            pass

    async def _run_active(self, coro: Any) -> None:
        """Run one prompt/command as a cancellable child task on the loop."""
        task = asyncio.create_task(coro)
        self._current_task = task
        try:
            await task
        except asyncio.CancelledError:
            if not self._closing:
                self._emit_session_error("cancelled")
        except BaseException as exc:  # pragma: no cover - defensive
            self._emit_session_error(str(exc))
        finally:
            if self._current_task is task:
                self._current_task = None

    async def _process_prompt(self, payload: str) -> None:
        session = self.session
        if session is None:
            return
        try:
            await session.handle_user_message(payload)
        except asyncio.CancelledError:
            raise
        except BaseException as exc:  # pragma: no cover - defensive
            session._emit_warning_event(
                f"session error: {exc}", source="session", level="error"
            )
        if not self._closing:
            self._emit_snapshot()

    async def _process_command(self, payload: str) -> None:
        try:
            await self._handle_command(payload)
        except asyncio.CancelledError:
            raise
        except BaseException as exc:  # pragma: no cover - defensive
            self._emit_session_error(str(exc))
        if not self._closing:
            self._emit_snapshot()

    def _wake(self) -> None:
        loop = self._loop
        wake = self._wake_event
        if loop is None or wake is None:
            return
        try:
            loop.call_soon_threadsafe(wake.set)
        except RuntimeError:
            pass

    def _request_stop(self) -> None:
        loop = self._loop
        if loop is None:
            return
        try:
            loop.call_soon_threadsafe(self._stop_on_loop)
        except RuntimeError:
            pass

    def _stop_on_loop(self) -> None:
        wake = self._wake_event
        if wake is not None:
            wake.set()
        task = self._current_task
        if task is not None and not task.done():
            task.cancel()

    # --- called from UI thread; all session access stays on worker ---------
    def _call(self, fn: Callable[[], Any]) -> Any:
        if self._startup_error is not None or not self._thread.is_alive():
            raise RuntimeError(
                self._startup_error or "session worker is not running"
            )
        result: queue.SimpleQueue[tuple[bool, Any]] = queue.SimpleQueue()
        self._requests.put(("call", (fn, result)))
        self._wake()
        try:
            ok, value = result.get(timeout=30.0)
        except queue.Empty as exc:
            raise RuntimeError("session worker did not answer in time") from exc
        if ok:
            return value
        raise value

    def prompt(self, text: str) -> None:
        self._requests.put(("prompt", text))
        self._wake()

    def start_turn_command(self, command: str) -> None:
        self._requests.put(("command", command))
        self._wake()

    def request_snapshot(self) -> None:
        self._requests.put(("snapshot", None))
        self._wake()

    def snapshot(self) -> ev.InspectionSnapshotEvent:
        return self._call(lambda: tui_adapter.collect_inspector_snapshot(self.session))

    def context_report(self) -> tuple[bool, str]:
        def run() -> tuple[bool, str]:
            session = self.session
            if session is None:
                return False, "Session belum siap."
            if session.lane != "executor":
                session.activate_executor()
            try:
                text = session.vault.scrub(session.render_context()).text
            except Exception as exc:
                return False, session.vault.scrub(f"Context error: {exc}").text
            self.adapter(
                tui_adapter.make_report_event(
                    session.vault,
                    title="Rincian konteks",
                    text=text,
                    kind="context",
                )
            )
            return True, text

        return self._call(run)

    def usage_report(self, days: int) -> tuple[bool, str]:
        def run() -> tuple[bool, str]:
            session = self.session
            if session is None:
                return False, "Session belum siap."
            try:
                text = session.render_usage(days)
            except (ValueError, FileNotFoundError) as exc:
                text = f"Usage: {exc}"
            except Exception as exc:
                text = f"Usage error: {exc}"
            text = session.vault.scrub(text).text
            self.adapter(
                tui_adapter.make_report_event(
                    session.vault,
                    title=f"Usage {days} hari",
                    text=text,
                    kind="usage",
                )
            )
            return True, text

        return self._call(run)

    def _emit_context_event(self) -> bool:
        session = self.session
        if session is None:
            return False
        try:
            text = session.vault.scrub(session.render_context()).text
        except Exception as exc:
            text = session.vault.scrub(f"Context error: {exc}").text
        self.adapter(
            tui_adapter.make_report_event(
                session.vault, title="Rincian konteks", text=text, kind="context"
            )
        )
        return True

    def _emit_usage_event(self, days: int) -> bool:
        session = self.session
        if session is None:
            return False
        try:
            text = session.render_usage(days)
        except (ValueError, FileNotFoundError) as exc:
            text = f"Usage: {exc}"
        except Exception as exc:
            text = f"Usage error: {exc}"
        text = session.vault.scrub(text).text
        self.adapter(
            tui_adapter.make_report_event(
                session.vault,
                title=f"Usage {days} hari",
                text=text,
                kind="usage",
            )
        )
        return True

    def _emit_local_notice(self, text: str) -> None:
        vault = LocalTokenVault(
            include_repo_git_shas=False, include_lockfile_hashes=False
        )
        self.adapter(
            tui_adapter.make_warning_event(
                vault, _scrub(vault, text), source="cockpit"
            )
        )

    def command(self, raw: str) -> None:
        self._requests.put(("command", raw.strip()))
        self._wake()

    async def _handle_command(self, raw: str) -> None:
        text = str(raw or "").strip()
        parsed = parse_slash_command(text)
        session = self.session
        if parsed is None:
            if session is not None:
                try:
                    await session.handle_user_message(text)
                except asyncio.CancelledError:
                    raise
                except BaseException as exc:  # pragma: no cover - defensive
                    session._emit_warning_event(
                        f"session error: {exc}",
                        source="session",
                        level="error",
                    )
            return
        name, _args = parsed
        if name == "/context":
            self._emit_context_event()
            return
        if name == "/usage":
            if _has_invalid_usage_suffix(text):
                self._emit_local_notice("Format: /usage [1|7|14|30]")
                return
            days = _parse_usage_days(text)
            if days is None:
                self._emit_local_notice("Format: /usage [1|7|14|30]")
                return
            self._emit_usage_event(days)
            return
        if session is None:
            return
        try:
            seq_before = getattr(session, "_turn_result_seq", 0)
            result = await session.handle_slash_command(text)
            if result is None:
                await session.handle_user_message(text)
                return
            if getattr(session, "_turn_result_seq", 0) == seq_before:
                session._emit_turn_result(result)
        except asyncio.CancelledError:
            raise
        except BaseException as exc:  # pragma: no cover - defensive
            session._emit_warning_event(
                f"session error: {exc}", source="session", level="error"
            )

    def close(self) -> None:
        self._closing = True
        self._request_stop()
        if (
            self._thread.is_alive()
            and threading.current_thread() is not self._thread
        ):
            self._thread.join(timeout=2.0)


if _TEXTUAL_AVAILABLE:

    class CockpitApp(App[None]):
        """Delta Cockpit read-only TUI shell (stages 1-2)."""

        MAX_STREAM_BUFFER_CHARS = 20_000
        MAX_EVENTS_PER_PUMP = 200

        CSS = """
        Screen {
            layout: vertical;
        }
        #top-bar {
            height: 1;
            width: 100%;
            padding: 0 1;
            background: $boost;
            color: $text;
        }
        #workspace {
            height: 1fr;
            width: 100%;
        }
        #rail-pane {
            width: 24;
            height: 100%;
            border: solid $primary;
            padding: 0 1;
            overflow-y: auto;
        }
        #transcript-box {
            width: 1fr;
            height: 100%;
            layout: vertical;
        }
        #transcript-pane {
            height: 1fr;
            padding: 0 1;
        }
        #stream-live {
            height: auto;
            max-height: 6;
            padding: 0 1;
            color: $text;
        }
        #inspector-pane {
            width: 34;
            height: 100%;
            border: solid $primary;
            padding: 0 1;
            overflow-y: auto;
        }
        #composer-row {
            height: 3;
            width: 100%;
            padding: 0 1;
        }
        #composer {
            width: 1fr;
        }
        #hint {
            padding: 0 1;
        }
        Screen.compact #rail-pane {
            width: 100%;
            height: 3;
            border: none;
            display: none;
        }
        Screen.compact #inspector-pane {
            display: none;
        }
        Screen.compact #rail-strip {
            display: block;
            width: 100%;
            height: 1;
            padding: 0 1;
        }
        Screen.minimal #rail-pane {
            display: none;
        }
        Screen.minimal #rail-strip {
            display: none;
        }
        Screen.minimal #inspector-pane {
            display: none;
        }
        #rail-strip {
            display: none;
            height: 1;
            width: 100%;
            padding: 0 1;
            background: $boost;
        }
        """

        BINDINGS = [
            ("ctrl+c", "quit", "Keluar"),
            ("ctrl+r", "refresh_inspector", "Refresh"),
        ]

        def __init__(
            self,
            *,
            config_path: Path | None = None,
            workspace: Path | None = None,
            model_override: str | None = None,
            session_id: str | None = None,
            client: Any | None = None,
            ledger_path: Path | None = None,
            usage_db_path: Path | None = None,
        ) -> None:
            super().__init__()
            self._config_path = Path(config_path).resolve()
            self._workspace = workspace
            self._model_override = model_override
            self._session_id = session_id
            self._client = client
            self._ledger_path = ledger_path
            self._usage_db_path = usage_db_path
            self.adapter = tui_adapter.EventAdapter()
            self.state = CockpitState()
            self._state_vault = LocalTokenVault(
                repo_root=self._workspace or self._config_path.parent,
                include_repo_git_shas=False,
                include_lockfile_hashes=False,
            )
            self.worker: _SessionWorker | None = None
            self._processed_events: list[ev.UIEvent] = []
            self._streamed_text: str = ""
            self._stream_buffer: str = ""
            self._pump_timer: Any = None
            self._unmounting = False
            self.last_error: str | None = None

        # --- lifecycle ----------------------------------------------------
        def compose(self) -> ComposeResult:  # type: ignore[valid-type]
            yield Static("Delta Cockpit", id="top-bar", markup=False)
            with Horizontal(id="workspace"):
                yield Static("Delta Rail", id="rail-pane", markup=False)
                with Container(id="transcript-box"):
                    yield RichLog(
                        id="transcript-pane",
                        max_lines=4000,
                        min_width=1,
                        wrap=True,
                        auto_scroll=True,
                        markup=False,
                        highlight=False,
                    )
                    yield Static("", id="stream-live", markup=False)
                yield Static("Delta Inspector", id="inspector-pane", markup=False)
            yield Static("", id="rail-strip", markup=False)
            with Container(id="composer-row"):
                yield Input(
                    id="composer",
                    placeholder="You> ketik prompt, /context, /usage, /exit",
                )
            yield Static(
                "/context  /usage  /exit", id="hint", markup=False
            )

        def on_mount(self) -> None:
            self._unmounting = False
            self._mount_worker()
            self._apply_layout_for_width(self.size.width)
            self._pump_events()
            self._pump_timer = self.set_interval(0.03, self._pump_events)
            self.query_one("#composer", Input).focus()

        def _mount_worker(self) -> None:
            worker = _SessionWorker(
                config_path=self._config_path,
                workspace=self._workspace,
                model_override=self._model_override,
                session_id=self._session_id,
                client=self._client,
                adapter=self.adapter,
                ledger_path=self._ledger_path,
                usage_db_path=self._usage_db_path,
            )
            self.worker = worker
            worker.start()
            if worker.startup_error:
                scrubbed_error = _scrub(
                    self._state_vault, worker.startup_error
                ).text
                self.last_error = scrubbed_error
                self.adapter(
                    ev.StartupErrorEvent(
                        text=_scrub(
                            self._state_vault,
                            f"Session error: {scrubbed_error}",
                        )
                    )
                )
                return
            self._emit_snapshot()

        def _emit_snapshot(self) -> None:
            worker = self.worker
            if worker is None or worker.startup_error:
                return
            try:
                snapshot = worker.snapshot()
            except Exception as exc:
                self.last_error = _scrub(
                    self._state_vault, f"Snapshot error: {exc}"
                ).text
                return
            self.adapter(snapshot)

        def _shutdown_worker(self) -> None:
            worker = self.worker
            if worker is not None:
                worker.close()

        def on_unmount(self) -> None:
            self._unmounting = True
            if self._pump_timer is not None:
                try:
                    self._pump_timer.stop()
                except Exception:
                    pass
                self._pump_timer = None
            # Consume queued events into state only; widgets are already gone.
            for event in self.adapter.drain():
                reduce_event(self.state, event)
                self._processed_events.append(event)
            self._shutdown_worker()

        async def action_quit(self) -> None:
            self._shutdown_worker()
            self.exit()

        def action_refresh_inspector(self) -> None:
            worker = self.worker
            if worker is not None:
                worker.request_snapshot()

        # --- responsive layout -------------------------------------------
        def on_resize(self, event: Any) -> None:
            self._apply_layout_for_width(int(event.size.width))

        def _apply_layout_for_width(self, width: int) -> None:
            if width >= 120:
                tier = "wide"
            elif width >= 80:
                tier = "compact"
            else:
                tier = "minimal"
            self.layout_tier = tier
            screen = self.screen
            screen.set_class(tier == "compact", "compact")
            screen.set_class(tier == "minimal", "minimal")

        # --- event pump & rendering --------------------------------------
        def _pump_events(self) -> None:
            if self._unmounting:
                return
            events = self.adapter.drain(self.MAX_EVENTS_PER_PUMP)
            if not events:
                return
            for event in events:
                reduce_event(self.state, event)
                self._processed_events.append(event)
            try:
                for event in events:
                    self._render_event(event)
                self._render_state_widgets()
            except NoMatches:
                # The screen may finish unmounting between a timer tick and
                # its callback during shutdown.
                self._unmounting = True

        def _transcript_widget(self) -> Any:
            return self.query_one("#transcript-pane", RichLog)

        def _stream_live_text(self) -> str:
            return self._stream_buffer

        def _append_stream_delta(self, text: str) -> None:
            combined = self._stream_buffer + text
            limit = int(self.MAX_STREAM_BUFFER_CHARS)
            if limit > 0 and len(combined) > limit:
                suffix = "… [dipotong]\n"
                keep = max(1, limit - len(suffix))
                combined = suffix + combined[-keep:]
                if len(combined) > limit:
                    combined = combined[-limit:]
            self._stream_buffer = combined

        def _update_stream_live(self) -> None:
            widget = self.query_one("#stream-live", Static)
            if self._stream_buffer:
                widget.update(Text("Assistant> " + self._stream_buffer))
            else:
                widget.update(Text(""))

        def _flush_stream_buffer(self, final_text: str | None = None) -> bool:
            """Move live streamed text into the bounded RichLog."""
            if not self._stream_buffer and not final_text:
                return False
            text = self._stream_buffer
            if final_text and final_text != text:
                text = final_text
            self._stream_buffer = ""
            self._streamed_text = text
            self._streaming_entry = None
            self._update_stream_live()
            if text:
                self._transcript_widget().write(Text("Assistant> " + text))
                return True
            return False

        def _render_event(self, event: ev.UIEvent) -> None:
            pane = self._transcript_widget()
            if (
                self._stream_buffer
                and isinstance(
                    event,
                    (
                        ev.UserMessageEvent,
                        ev.ToolResultEvent,
                        ev.ReceiptEvent,
                        ev.WarningEvent,
                        ev.RouterAttemptEvent,
                    ),
                )
            ):
                self._flush_stream_buffer()
                self._streamed_text = ""
            if isinstance(event, ev.UserMessageEvent):
                self._flush_stream_buffer()
                self._streamed_text = ""
                pane.write(Text("You> " + event.text.text, style="bold"))
            elif isinstance(event, ev.StreamDeltaEvent):
                self._append_stream_delta(event.text.text)
                self._update_stream_live()
            elif isinstance(event, ev.StreamResetEvent):
                if event.cancelled_partial and self._stream_buffer:
                    self._append_stream_delta(" [dibatalkan]")
                self._flush_stream_buffer()
                self._streamed_text = ""
            elif isinstance(event, ev.ToolCallEvent):
                self._flush_stream_buffer()
                self._streamed_text = ""
                pane.write(
                    Text(
                        f"[tool call {event.tool_name.text}] {event.arguments.text}",
                        style="cyan",
                    )
                )
            elif isinstance(event, ev.ToolResultEvent):
                style = "green" if event.ok else "red"
                label = "result" if event.ok else "result error"
                pane.write(
                    Text(
                        f"[tool {label} {event.tool_name.text}] {event.text.text}",
                        style=style,
                    )
                )
            elif isinstance(event, ev.ReceiptEvent):
                pane.write(
                    Text(f"[receipt] {event.pointer.text}", style="magenta")
                )
            elif isinstance(event, ev.WarningEvent):
                pane.write(
                    Text(
                        f"[{event.source}] {event.text.text}",
                        style="yellow" if event.level != "error" else "red",
                    )
                )
            elif isinstance(event, ev.RouterAttemptEvent):
                pane.write(Text(f"[router] {event.line.text}", style="yellow"))
            elif isinstance(event, ev.ReportEvent):
                self._flush_stream_buffer()
                self._streamed_text = ""
                pane.write(
                    Text(
                        f"[{event.title.text}]\n{event.text.text}", style="bright_blue"
                    )
                )
            elif isinstance(event, ev.TurnResultEvent):
                text = event.text.text
                if event.failed:
                    self._stream_buffer = ""
                    self._update_stream_live()
                    if text:
                        pane.write(Text(text, style="red"))
                    self._streamed_text = ""
                elif event.streamed:
                    if self._stream_buffer:
                        self._flush_stream_buffer(text)
                    elif text and self._streamed_text and text != self._streamed_text:
                        # e.g. escalation/plan notice already rendered elsewhere.
                        pane.write(Text(text, style="yellow"))
                    self._streamed_text = ""
                else:
                    self._flush_stream_buffer()
                    if text:
                        pane.write(Text("Assistant> " + text))
                    self._streamed_text = ""
            elif isinstance(event, ev.StartupErrorEvent):
                pane.write(Text(event.text.text, style="red"))

        def _render_state_widgets(self) -> None:
            state = self.state
            top = self._top_bar_text()
            self.query_one("#top-bar", Static).update(Text(top, style="bold"))
            rail = self._rail_text()
            self.query_one("#rail-pane", Static).update(Text(rail))
            self.query_one("#rail-strip", Static).update(
                Text(self._compact_rail_text())
            )
            inspector = self._inspector_text()
            self.query_one("#inspector-pane", Static).update(Text(inspector))

        # --- text builders (pure, testable) ------------------------------
        def _top_bar_text(self) -> str:
            state = self.state
            model = state.model_id or "-"
            if state.context_tokens is not None and state.context_limit:
                usage = f"{int(state.context_tokens)}/{int(state.context_limit)}"
            elif state.context_limit:
                usage = f"-/{int(state.context_limit)}"
            else:
                usage = "-"
            if state.cache_ratio is not None:
                cache = f"{state.cache_ratio * 100:.1f}%"
            else:
                cache = "tidak diketahui"
            if state.cost_unknown or state.session_cost_idr is None:
                cost = "-"
            else:
                cost = f"{state.currency} {state.session_cost_idr:,.2f}"
            status = state.usage_status or "unknown"
            connection = state.connection or "unknown"
            busy = "sibuk" if state.busy else "idle"
            lane = state.lane or "-"
            return (
                f"DeltaHarness | {state.session_id or '-'} | {model} | {lane} | "
                f"{usage} | cache {cache} | {cost} (estimasi) | {status} | "
                f"koneksi {connection} | {busy}"
            )

        def _rail_text(self) -> str:
            lines = ["Delta Rail"]
            for entry in self.state.rail[-40:]:
                lines.append(f"{entry.label} {entry.detail}".strip())
            if len(self.state.rail) > 40:
                lines.insert(1, f"… {len(self.state.rail) - 40} entri lama")
            return "\n".join(lines)

        def _compact_rail_text(self) -> str:
            state = self.state
            parts = [f"T{state.turn_counter}", f"Epoch {state.epoch_number}"]
            if state.rail:
                last = state.rail[-1]
                parts.append(f"{last.label} {last.detail}".strip())
            return " | ".join(parts)

        def _inspector_text(self) -> str:
            state = self.state
            lines = [
                "Delta Inspector (read-only)",
                f"Kapsul: epoch {state.epoch_number} | total {state.inspector_total_tokens} tok",
                f"  {state.capsule_pinned}",
                f"  {state.capsule_frozen}",
                f"  {state.capsule_window}",
                f"  hash {state.pinned_hash or '-'} | fence {state.fence_tokens}",
                "Budget:",
            ]
            for line in state.budget_lines:
                lines.append(f"  {line}")
            lines.append("File Ledger:")
            if state.file_ledger:
                for row in state.file_ledger[:10]:
                    lines.append(
                        f"  {row.path} [{row.zoom_level}] {row.visible_ranges}"
                    )
            else:
                lines.append("  (kosong)")
            lines.append("JIT Rules:")
            for rule in state.jit_rules[:10]:
                lines.append(f"  {rule}")
            lines.append("Receipts:")
            if state.receipts:
                for receipt in state.receipts[:10]:
                    lines.append(f"  {receipt}")
            else:
                lines.append("  (kosong)")
            if state.context_text:
                lines.append("Konteks terakhir:")
                lines.append(state.context_text)
            if state.usage_text:
                lines.append("Usage terakhir:")
                lines.append(state.usage_text)
            return "\n".join(lines)

        # --- composer -----------------------------------------------------
        def on_input_submitted(self, event: Any) -> None:
            input_widget = self.query_one("#composer", Input)
            raw = str(event.value or "").strip()
            input_widget.value = ""
            if not raw:
                return
            parsed = parse_slash_command(raw)
            if (
                parsed is not None
                and parsed[0] in {"/exit", "/quit"}
                and not parsed[1]
            ):
                self._shutdown_worker()
                self.exit()
                return
            worker = self.worker
            if worker is None:
                return
            if parsed is not None:
                worker.command(raw)
            else:
                worker.prompt(raw)


# Imported lazily at call sites to avoid a hard cli -> tui.app dependency.


def run_tui(
    *,
    config_path: Path | None = None,
    workspace: Path | None = None,
    model_override: str | None = None,
    session_id: str | None = None,
    client: Any | None = None,
    ledger_path: Path | None = None,
    usage_db_path: Path | None = None,
) -> None:
    """Launch the Delta Cockpit Textual app (optional ``tui`` extra)."""
    _import_textual()
    if config_path is None:
        from delta_harness.config import find_config

        found = find_config()
        if found is None:
            raise FileNotFoundError("harness.config.json not found")
        config_path = found
    assert CockpitApp is not None
    app = CockpitApp(
        config_path=config_path,
        workspace=workspace,
        model_override=model_override,
        session_id=session_id,
        client=client,
        ledger_path=ledger_path,
        usage_db_path=usage_db_path,
    )
    app.run()
