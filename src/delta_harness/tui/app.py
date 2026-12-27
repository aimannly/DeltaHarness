"""Delta Cockpit Textual app (FR-32 Tahap A).

The app owns a dedicated worker thread that creates, uses and closes exactly
one :class:`HarnessSession`.  All session work (including SQLite access)
stays on that thread; events are queued through a thread-safe adapter and
rendered on the UI thread.  Confirmation requests are always denied in this
stage.
"""

from __future__ import annotations

import asyncio
import queue
import re
import threading
import time
from pathlib import Path
from typing import Any, Callable

from rich.text import Text

from delta_harness.compiler.vault import LocalTokenVault, ScrubbedText
from delta_harness.config import load_config
from delta_harness.slash_commands import parse_slash_command
from delta_harness.tui import adapter as tui_adapter
from delta_harness.tui import events as ev
from delta_harness.tui import palette as palette_mod
from delta_harness.tui import render
from delta_harness.tui.palette import (
    COMMANDS,
    PaletteCommand,
    filter_commands,
    is_exact_command_text,
    palette_query_for_text,
)
from delta_harness.tui.state import CockpitState, reduce_event

__all__ = ["CockpitApp", "TuiUnavailableError", "run_tui"]

_USAGE_DAYS = (1, 7, 14, 30)
_VAULT_MARKER_RE = re.compile(r"\[SEC_\d+\]")
_PATCH_TOOLS = {"patch_symbol", "write_file", "replace_text"}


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
    from textual import events as textual_events
    from textual.app import App, ComposeResult
    from textual.binding import Binding
    from textual.containers import Container, Horizontal
    from textual.css.query import NoMatches
    from textual.widgets import RichLog, Static, TextArea

    _TEXTUAL_AVAILABLE = True
except Exception:  # pragma: no cover - exercised only without the extra
    App = object  # type: ignore[assignment,misc]
    ComposeResult = Any  # type: ignore[misc,assignment]
    Binding = Any  # type: ignore[assignment,misc]
    Container = object  # type: ignore[assignment,misc]
    Horizontal = object  # type: ignore[assignment,misc]
    RichLog = object  # type: ignore[assignment,misc]
    Static = object  # type: ignore[assignment,misc]
    TextArea = object  # type: ignore[assignment,misc]
    textual_events = Any  # type: ignore[assignment,misc]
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
            self.adapter(tui_adapter.make_session_info_event(session))
        except Exception:
            pass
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

    def _emit_cancel_warning(self) -> None:
        text = "Turn dibatalkan oleh pengguna (Esc)."
        session = self.session
        if session is not None:
            try:
                session._emit_warning_event(
                    text,
                    source="session",
                    level="warning",
                )
                return
            except Exception:
                pass
        vault = LocalTokenVault(
            include_repo_git_shas=False, include_lockfile_hashes=False
        )
        try:
            self.adapter(
                tui_adapter.make_warning_event(
                    vault, text, source="session", level="warning"
                )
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
                self._emit_cancel_warning()
                self._emit_snapshot()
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

    def _cancel_current_on_loop(self) -> None:
        task = self._current_task
        if task is not None and not task.done():
            task.cancel()

    def cancel_current_turn(self) -> None:
        """Cancel the active prompt/command task without closing the session."""
        loop = self._loop
        if loop is None:
            return
        try:
            loop.call_soon_threadsafe(self._cancel_current_on_loop)
        except RuntimeError:
            pass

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

    class CockpitComposer(TextArea):
        """Multiline composer with a ``value`` alias and palette keys."""

        @property
        def value(self) -> str:  # type: ignore[override]
            return self.text

        @value.setter
        def value(self, text: str) -> None:
            self.load_text("" if text is None else str(text))
            try:
                self.move_cursor(self.document.end)
            except Exception:
                pass
            try:
                app = self.app
            except Exception:
                app = None
            if app is not None and hasattr(app, "_on_composer_value_changed"):
                app._on_composer_value_changed()

        def _insert_newline(self) -> None:
            start, end = self.selection
            self.replace("\n", start, end, maintain_selection_offset=False)

        async def _on_key(self, event: Any) -> None:
            key = str(getattr(event, "key", "") or "")
            try:
                app = self.app
            except Exception:
                app = None
            if key == "enter":
                event.stop()
                event.prevent_default()
                if app is not None and hasattr(app, "handle_composer_enter"):
                    app.handle_composer_enter()
                return
            if key in {"shift+enter", "ctrl+j", "ctrl+enter"}:
                event.stop()
                event.prevent_default()
                self._insert_newline()
                return
            if (
                app is not None
                and hasattr(app, "handle_composer_palette_key")
                and app.handle_composer_palette_key(key)
            ):
                event.stop()
                event.prevent_default()
                return
            await super()._on_key(event)

    class InspectorPane(Static):
        """Read-only inspector; clicking the tab row switches tabs."""

        def on_click(self, event: Any) -> None:
            try:
                offset = event.get_content_offset(self)
            except Exception:
                offset = None
            if offset is None:
                return
            try:
                app = self.app
            except Exception:
                return
            if hasattr(app, "handle_inspector_click"):
                app.handle_inspector_click(offset.y, offset.x)
            event.stop()

    class CockpitApp(App[None]):
        """Delta Cockpit TUI (Tahap A)."""

        MAX_STREAM_BUFFER_CHARS = 20_000
        MAX_EVENTS_PER_PUMP = 200
        SPINNER_FRAMES = "|/-\\"

        CSS = """
        Screen {
            layout: vertical;
            background: #0d1117;
            color: #e6edf3;
        }
        #top-bar {
            height: 2;
            width: 100%;
            padding: 0 1;
            background: #161b22;
            color: #e6edf3;
            border-bottom: solid #29313e;
        }
        #workspace {
            height: 1fr;
            width: 100%;
            background: #0d1117;
        }
        #rail-pane {
            width: 18;
            height: 100%;
            padding: 1 1 0 1;
            background: #0d1117;
            color: #e6edf3;
            border-right: solid #2a3240;
            overflow-y: auto;
        }
        #transcript-box {
            width: 1fr;
            height: 100%;
            layout: vertical;
            background: #0d1117;
        }
        #transcript-pane {
            height: 1fr;
            padding: 0 2;
            background: #0d1117;
            color: #e6edf3;
            scrollbar-size-vertical: 1;
        }
        #stream-live {
            height: auto;
            max-height: 5;
            padding: 0 2;
            background: #0d1117;
            color: #e6edf3;
        }
        #transcript-footer {
            height: 1;
            padding: 0 2;
            background: #0d1117;
            color: #7d8590;
        }
        #inspector-pane {
            width: 36;
            height: 100%;
            padding: 1 1 0 1;
            background: #161b22;
            color: #e6edf3;
            border-left: solid #2a3240;
            overflow-y: auto;
        }
        #rail-strip {
            display: none;
            height: 1;
            width: 100%;
            padding: 0 2;
            background: #161b22;
            color: #e6edf3;
        }
        #palette {
            display: none;
            height: auto;
            max-height: 9;
            padding: 0 2;
            background: #161b22;
            color: #e6edf3;
            border-top: solid #2a3240;
        }
        #palette.palette-open {
            display: block;
        }
        #composer-shell {
            height: 5;
            width: 1fr;
            margin: 0 2;
            background: #161b22;
            border-top: solid #2a3240;
            border-bottom: solid #2a3240;
            layout: vertical;
        }
        #composer-body {
            height: 1fr;
            width: 100%;
            background: #161b22;
        }
        #composer-bar {
            width: 1;
            height: 100%;
            background: #38bdf8;
            color: #38bdf8;
        }
        #composer-main {
            width: 1fr;
            height: 100%;
            layout: vertical;
            padding: 0 2 1 2;
            background: #161b22;
        }
        #composer-head {
            height: 1;
            background: #161b22;
            color: #7d8590;
        }
        #composer {
            width: 1fr;
            height: 1fr;
            border: none;
            padding: 0;
            background: #1f232a;
            color: #e6edf3;
        }
        #composer:focus {
            border: none;
        }
        #composer .text-area--cursor-line {
            background: #1f232a;
        }
        #composer .text-area--placeholder {
            color: #7d8590;
        }
        #status-bar {
            height: 1;
            width: 100%;
            padding: 0 2;
            background: #0d1117;
            color: #e6edf3;
        }
        Screen.compact #rail-pane {
            display: none;
        }
        Screen.compact #rail-strip {
            display: block;
            width: 100%;
            height: 1;
            padding: 0 2;
        }
        Screen.compact #inspector-pane {
            display: none;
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
        Screen.compact #top-bar {
            height: 3;
        }
        Screen.minimal #top-bar {
            height: 3;
        }
        Screen.compact #status-bar {
            height: 3;
        }
        Screen.minimal #status-bar {
            height: 3;
        }
        #workspace.inspector-hidden #inspector-pane {
            display: none;
        }
        #workspace.inspector-overlay #transcript-box {
            display: none;
        }
        #workspace.inspector-overlay #inspector-pane {
            display: block;
            width: 100%;
            border-left: none;
        }
        """

        BINDINGS = [
            Binding("ctrl+c", "quit", "Keluar", priority=True),
            Binding("ctrl+b", "toggle_inspector", "Inspector", priority=True),
            Binding("ctrl+p", "toggle_palette", "Palet", priority=True),
            Binding("escape", "dismiss_or_cancel", "Batal", priority=True),
            Binding("ctrl+1", "tab_kapsul", "Kapsul", priority=True, show=False),
            Binding("ctrl+2", "tab_ledger", "Ledger", priority=True, show=False),
            Binding("ctrl+3", "tab_receipts", "Receipts", priority=True, show=False),
            Binding("ctrl+4", "tab_usage", "Usage", priority=True, show=False),
            Binding("ctrl+r", "refresh_inspector", "Refresh", priority=True, show=False),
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
            self._tick_timer: Any = None
            self._unmounting = False
            self._widget_ready = False
            self.last_error: str | None = None

            self.layout_tier = "wide"
            self._layout_width = 120
            self._tier: str | None = None
            self._inspector_tab = "Kapsul"
            self._inspector_wide_open = True
            self._inspector_overlay_open = False

            self._shown_vault_markers: set[str] = set()
            self._pending_tool_calls: dict[str, ev.ToolCallEvent] = {}
            self._pending_tool_order: list[str] = []
            self._shown_receipts: set[str] = set()
            self._spinner_index = 0
            self._busy_started_at: float | None = None

            self.palette_visible = False
            self.palette_items: list[PaletteCommand] = []
            self.palette_index = 0
            self.palette_query = ""
            self._palette_forced = False
            self._palette_suppressed_text: str | None = None

        # --- lifecycle ----------------------------------------------------
        def compose(self) -> ComposeResult:  # type: ignore[valid-type]
            yield Static("", id="top-bar", markup=False)
            with Horizontal(id="workspace"):
                yield Static("", id="rail-pane", markup=False)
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
                    yield Static("", id="transcript-footer", markup=False)
                yield InspectorPane("", id="inspector-pane", markup=False)
            yield Static("", id="rail-strip", markup=False)
            yield Static("", id="palette", markup=False)
            with Container(id="composer-shell"):
                with Horizontal(id="composer-body"):
                    yield Static("", id="composer-bar", markup=False)
                    with Container(id="composer-main"):
                        yield Static("", id="composer-head", markup=False)
                        yield CockpitComposer(
                            id="composer",
                            placeholder="Tulis prompt...",
                            show_line_numbers=False,
                            soft_wrap=True,
                        )
            yield Static("", id="status-bar", markup=False)

        def on_mount(self) -> None:
            self._unmounting = False
            self._widget_ready = True
            self._mount_worker()
            self._apply_layout_for_width(self.size.width)
            self._render_state_widgets()
            self._sync_palette()
            self._pump_events()
            self._pump_timer = self.set_interval(0.03, self._pump_events)
            self._tick_timer = self.set_interval(0.1, self._tick)
            self._focus_composer()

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
            self._widget_ready = False
            for timer in (self._pump_timer, self._tick_timer):
                if timer is not None:
                    try:
                        timer.stop()
                    except Exception:
                        pass
            self._pump_timer = None
            self._tick_timer = None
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
            previous = self._tier
            changed = previous is not None and tier != previous
            if changed:
                self._inspector_overlay_open = False
                if tier == "wide":
                    self._inspector_wide_open = True
            self._tier = tier
            self.layout_tier = tier
            self._layout_width = int(width)
            try:
                screen = self.screen
                screen.set_class(tier == "compact", "compact")
                screen.set_class(tier == "minimal", "minimal")
                screen.set_class(tier == "wide" and width >= 130, "roomy")
            except Exception:
                pass
            self._refresh_layout_classes()
            if changed and self._widget_ready:
                try:
                    self._render_state_widgets()
                except NoMatches:
                    pass

        def _refresh_layout_classes(self) -> None:
            try:
                workspace = self.query_one("#workspace")
            except NoMatches:
                return
            wide = self.layout_tier == "wide"
            workspace.set_class(
                wide and not self._inspector_wide_open, "inspector-hidden"
            )
            workspace.set_class(
                (not wide) and self._inspector_overlay_open, "inspector-overlay"
            )

        # --- inspector tabs ----------------------------------------------
        @property
        def inspector_tab(self) -> str:
            return self._inspector_tab

        def set_inspector_tab(self, tab: str, *, open_overlay: bool = False) -> None:
            self._inspector_tab = render.normalize_inspector_tab(tab)
            if self.layout_tier == "wide":
                self._inspector_wide_open = True
            elif open_overlay:
                self._inspector_overlay_open = True
            self._refresh_layout_classes()
            self._update_inspector_widget()
            self._focus_composer()

        def handle_inspector_click(self, row: Any, col: Any) -> None:
            try:
                row_index = int(row)
                column = int(col)
            except (TypeError, ValueError):
                return
            if row_index == 1:
                for label, start, end in render.inspector_tab_layout():
                    if start <= column < end:
                        self.set_inspector_tab(label)
                        return
            self._focus_composer()

        def action_toggle_inspector(self) -> None:
            if self.layout_tier == "wide":
                self._inspector_wide_open = not self._inspector_wide_open
            else:
                self._inspector_overlay_open = not self._inspector_overlay_open
            self._refresh_layout_classes()
            self._focus_composer()

        def action_tab_kapsul(self) -> None:
            self.set_inspector_tab("Kapsul", open_overlay=True)

        def action_tab_ledger(self) -> None:
            self.set_inspector_tab("Ledger", open_overlay=True)

        def action_tab_receipts(self) -> None:
            self.set_inspector_tab("Receipts", open_overlay=True)

        def action_tab_usage(self) -> None:
            self.set_inspector_tab("Usage", open_overlay=True)

        # --- palette ------------------------------------------------------
        def _composer_widget(self) -> Any:
            return self.query_one("#composer", CockpitComposer)

        def _composer_text(self) -> str:
            try:
                return str(self._composer_widget().text)
            except Exception:
                return ""

        def _focus_composer(self) -> None:
            try:
                self._composer_widget().focus()
            except Exception:
                pass

        def _on_composer_value_changed(self) -> None:
            self._sync_palette()

        def on_text_area_changed(self, event: Any) -> None:
            self._sync_palette()

        def _set_palette_state(
            self, visible: bool, items: list[PaletteCommand], query: str
        ) -> None:
            old_names = tuple(command.name for command in self.palette_items)
            old_query = self.palette_query
            old_visible = self.palette_visible
            new_names = tuple(command.name for command in items)
            self.palette_visible = bool(visible)
            self.palette_items = list(items) if visible else []
            self.palette_query = query if visible else ""
            if not self.palette_visible:
                self.palette_index = 0
            elif (
                not old_visible
                or new_names != old_names
                or self.palette_query != old_query
                or self.palette_index >= len(self.palette_items)
            ):
                self.palette_index = 0
            if self._widget_ready:
                self._update_palette_widget()

        def _sync_palette(self) -> None:
            if not self._widget_ready:
                return
            text = self._composer_text()
            if (
                self._palette_suppressed_text is not None
                and text != self._palette_suppressed_text
            ):
                self._palette_suppressed_text = None
            visible = False
            items: list[PaletteCommand] = []
            query = ""
            if self._palette_forced:
                slash_query = palette_query_for_text(text)
                if slash_query is not None:
                    items = filter_commands(slash_query)
                    query = slash_query
                else:
                    items = list(COMMANDS)
                visible = True
            elif self._palette_suppressed_text == text:
                visible = False
            else:
                slash_query = palette_query_for_text(text)
                if slash_query is not None and not is_exact_command_text(text):
                    items = filter_commands(slash_query)
                    query = slash_query
                    visible = True
            self._set_palette_state(visible, items, query)

        def _update_palette_widget(self) -> None:
            try:
                widget = self.query_one("#palette", Static)
            except NoMatches:
                return
            widget.set_class(bool(self.palette_visible), "palette-open")
            if self.palette_visible:
                widget.update(
                    render.render_palette(
                        self.palette_items,
                        self.palette_index,
                        self.palette_query,
                        max_items=5,
                    )
                )
            else:
                widget.update(Text(""))

        def move_palette_selection(self, delta: int) -> bool:
            self._sync_palette()
            if not self.palette_visible or not self.palette_items:
                return False
            count = len(self.palette_items)
            self.palette_index = (self.palette_index + int(delta)) % count
            self._update_palette_widget()
            return True

        def accept_palette_selection(self) -> bool:
            self._sync_palette()
            if not self.palette_visible or not self.palette_items:
                return False
            index = max(0, min(self.palette_index, len(self.palette_items) - 1))
            command = self.palette_items[index]
            completion = command.name
            if "<" in command.usage:
                completion += " "
            self._palette_forced = False
            self._palette_suppressed_text = None
            try:
                composer = self._composer_widget()
                composer.value = completion
                composer.focus()
            except NoMatches:
                return False
            self._sync_palette()
            return True

        def handle_composer_palette_key(self, key: str) -> bool:
            self._sync_palette()
            if not self.palette_visible:
                return False
            if key in {"up", "down"}:
                if not self.palette_items:
                    return False
                self.move_palette_selection(-1 if key == "up" else 1)
                return True
            if key == "tab":
                if self.palette_items:
                    self.accept_palette_selection()
                return True
            return False

        def handle_composer_enter(self) -> None:
            self._sync_palette()
            text = self._composer_text()
            if (
                self.palette_visible
                and self.palette_items
                and not is_exact_command_text(text)
            ):
                self.accept_palette_selection()
                return
            self.submit_composer_text(text)

        def _close_palette(self) -> bool:
            if not self.palette_visible:
                return False
            self._palette_forced = False
            self._palette_suppressed_text = self._composer_text()
            self._sync_palette()
            return True

        def action_toggle_palette(self) -> None:
            if self._palette_forced and self.palette_visible:
                self._palette_forced = False
                self._palette_suppressed_text = self._composer_text()
            else:
                self._palette_forced = True
                self._palette_suppressed_text = None
            self._sync_palette()
            self._focus_composer()

        def action_dismiss_or_cancel(self) -> None:
            if self._close_palette():
                return
            worker = self.worker
            if worker is not None:
                worker.cancel_current_turn()

        # --- composer submit ---------------------------------------------
        def submit_composer_text(self, raw: str) -> None:
            text = str(raw or "").strip()
            try:
                composer = self._composer_widget()
                composer.value = ""
                composer.focus()
            except NoMatches:
                composer = None
            self._palette_forced = False
            self._palette_suppressed_text = None
            self._sync_palette()
            if not text:
                return
            parsed = parse_slash_command(text)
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
                worker.command(text)
            else:
                worker.prompt(text)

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
            self._sync_busy_clock()
            try:
                for event in events:
                    self._render_event(event)
                self._render_state_widgets()
            except NoMatches:
                # The screen may finish unmounting between a timer tick and
                # its callback during shutdown.
                self._unmounting = True

        def _sync_busy_clock(self) -> None:
            if self.state.busy:
                if self._busy_started_at is None:
                    self._busy_started_at = time.monotonic()
            else:
                self._busy_started_at = None

        def _elapsed_seconds(self) -> float | None:
            if not self.state.busy or self._busy_started_at is None:
                return None
            return max(0.0, time.monotonic() - self._busy_started_at)

        def _spinner_frame(self) -> str:
            frames = self.SPINNER_FRAMES
            return frames[self._spinner_index % len(frames)]

        def _tick(self) -> None:
            if self._unmounting:
                return
            if not self.state.busy:
                return
            self._spinner_index = (self._spinner_index + 1) % len(
                self.SPINNER_FRAMES
            )
            try:
                self._update_activity_widgets()
            except NoMatches:
                self._unmounting = True

        def _update_activity_widgets(self) -> None:
            state = self.state
            spinner = self._spinner_frame()
            elapsed = self._elapsed_seconds()
            self.query_one("#status-bar", Static).update(
                render.render_status_bar(
                    state,
                    spinner=spinner,
                    elapsed_seconds=elapsed,
                    width=self._current_width(),
                )
            )
            self.query_one("#rail-strip", Static).update(
                render.render_rail_strip(
                    state, spinner=spinner, elapsed_seconds=elapsed
                )
            )
            self.query_one("#transcript-footer", Static).update(
                render.render_footer_text(
                    state,
                    spinner=spinner,
                    elapsed_seconds=elapsed,
                    width=max(24, self._current_width() - 4),
                )
            )

        def _transcript_widget(self) -> Any:
            return self.query_one("#transcript-pane", RichLog)

        def _stream_live_widget(self) -> Any:
            return self.query_one("#stream-live", Static)

        def _write_block(self, block: Any) -> None:
            if block is None:
                return
            if isinstance(block, Text):
                if not block.plain:
                    return
                block = render.Block(
                    block, accent=None, bg=render.BG, bar=0, gap_before=True
                )
            if not str(block):
                return
            self._transcript_widget().write(block, expand=True)

        def _write_assistant(self, text: str) -> None:
            if not text:
                return
            self._write_block(
                render.Block(
                    render.render_assistant_markdown(text, state=self.state),
                    accent=None,
                    bg=render.BG,
                    bar=0,
                    gap_before=True,
                )
            )

        def _emit_new_vault_markers(self, text: str) -> None:
            if not text:
                return
            new_markers: list[str] = []
            for match in _VAULT_MARKER_RE.finditer(str(text)):
                marker = match.group(0)
                if marker in self._shown_vault_markers:
                    continue
                self._shown_vault_markers.add(marker)
                new_markers.append(marker)
            if new_markers:
                self._write_block(render.render_vault_card(new_markers))

        def _stream_live_text(self) -> str:
            return self._stream_buffer

        def _append_stream_delta(self, text: str) -> None:
            combined = self._stream_buffer + text
            limit = int(self.MAX_STREAM_BUFFER_CHARS)
            if limit > 0 and len(combined) > limit:
                suffix = "... [dipotong]\n"
                keep = max(1, limit - len(suffix))
                combined = suffix + combined[-keep:]
                if len(combined) > limit:
                    combined = combined[-limit:]
            self._stream_buffer = combined

        def _update_stream_live(self) -> None:
            widget = self._stream_live_widget()
            if self._stream_buffer:
                widget.update(
                    render.render_stream_live(
                        self._stream_buffer, state=self.state
                    )
                )
            else:
                widget.update(Text(""))

        def _flush_stream_buffer(self, final_text: str | None = None) -> bool:
            """Move live streamed text into the bounded RichLog."""
            if not self._stream_buffer and not final_text:
                self._update_stream_live()
                return False
            text = self._stream_buffer
            if final_text and final_text != text:
                text = final_text
            self._stream_buffer = ""
            self._streamed_text = text
            self._update_stream_live()
            if text:
                self._write_assistant(text)
                self._emit_new_vault_markers(text)
                return True
            return False

        # --- tool call / receipt rendering helpers ------------------------
        def _remember_tool_call(self, event: ev.ToolCallEvent) -> None:
            call_id = str(event.call_id.text)
            if call_id not in self._pending_tool_calls:
                self._pending_tool_order.append(call_id)
            self._pending_tool_calls[call_id] = event
            while len(self._pending_tool_order) > 64:
                old = self._pending_tool_order.pop(0)
                self._pending_tool_calls.pop(old, None)

        def _pop_tool_call(self, call_id: str) -> ev.ToolCallEvent | None:
            event = self._pending_tool_calls.pop(call_id, None)
            try:
                self._pending_tool_order.remove(call_id)
            except ValueError:
                pass
            return event

        def _flush_pending_tool_calls(self) -> None:
            if not self._pending_tool_order:
                self._pending_tool_calls.clear()
                return
            for call_id in list(self._pending_tool_order):
                event = self._pending_tool_calls.pop(call_id, None)
                if event is None:
                    continue
                self._write_block(
                    render.render_tool_card(
                        event.tool_name.text,
                        event.arguments.text,
                        "",
                        finished=False,
                    )
                )
                self._emit_new_vault_markers(event.arguments.text)
            self._pending_tool_order.clear()

        def _render_receipt(
            self, receipt_id: str, pointer: str, tool_name: str = ""
        ) -> bool:
            markers = tui_adapter.extract_receipt_markers(pointer)
            marker_id = markers[0][0] if markers else ""
            rid = str(receipt_id or "").strip() or marker_id
            key = rid or str(pointer or "").strip()[:48]
            if not key or key in self._shown_receipts:
                return False
            self._shown_receipts.add(key)
            if len(self._shown_receipts) > 500:
                keep = sorted(self._shown_receipts)[-250:]
                self._shown_receipts = set(keep)
            self._write_block(
                render.render_receipt_card(rid, pointer, tool_name)
            )
            self._emit_new_vault_markers(pointer)
            return True

        def _render_tool_result(self, event: ev.ToolResultEvent) -> None:
            tool_name = event.tool_name.text
            text = event.text.text
            call = self._pop_tool_call(str(event.call_id.text))
            arguments = call.arguments.text if call is not None else ""
            if call is not None:
                self._emit_new_vault_markers(arguments)
            pointers = tui_adapter.extract_receipt_markers(text)
            if pointers:
                for rid, pointer in pointers:
                    self._render_receipt(rid, pointer, tool_name)
                self._emit_new_vault_markers(text)
                return
            error_code = ""
            if not event.ok:
                error_code, _message = render.parse_tool_error(text)
            token_estimate = max(1, len(text) // 4)
            self._write_block(
                render.render_tool_card(
                    tool_name,
                    arguments,
                    text,
                    ok=bool(event.ok),
                    error_code=error_code,
                    token_estimate=token_estimate,
                )
            )
            if event.ok and tool_name in _PATCH_TOOLS:
                diff_card = render.render_diff_card(text)
                if diff_card is not None:
                    self._write_block(diff_card)
            self._emit_new_vault_markers(text)

        def _render_event(self, event: ev.UIEvent) -> None:
            if (
                self._stream_buffer
                and isinstance(
                    event,
                    (
                        ev.UserMessageEvent,
                        ev.ToolCallEvent,
                        ev.ToolResultEvent,
                        ev.ReceiptEvent,
                        ev.WarningEvent,
                        ev.RouterAttemptEvent,
                        ev.ReportEvent,
                    ),
                )
            ):
                self._flush_stream_buffer()
            if isinstance(event, ev.UserMessageEvent):
                self._flush_stream_buffer()
                self._flush_pending_tool_calls()
                self._streamed_text = ""
                self._write_block(render.render_user_card(event.text.text))
                self._emit_new_vault_markers(event.text.text)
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
                self._remember_tool_call(event)
            elif isinstance(event, ev.ToolResultEvent):
                self._flush_stream_buffer()
                self._render_tool_result(event)
            elif isinstance(event, ev.ReceiptEvent):
                self._render_receipt(
                    event.receipt_id.text,
                    event.pointer.text,
                    event.tool_name.text,
                )
            elif isinstance(event, ev.WarningEvent):
                self._write_block(
                    render.render_warning_card(
                        event.source, event.text.text, level=event.level
                    )
                )
                self._emit_new_vault_markers(event.text.text)
            elif isinstance(event, ev.RouterAttemptEvent):
                self._write_block(
                    render.Block(
                        render.render_router_block(
                            event.kind.text, event.line.text
                        ),
                        accent=render.YELLOW,
                        bg=render.PANEL,
                        bar=1,
                        gap_before=True,
                    )
                )
                self._emit_new_vault_markers(event.line.text)
            elif isinstance(event, ev.ReportEvent):
                self._flush_stream_buffer()
                if event.kind in {"context", "usage"}:
                    self._write_block(
                        render.render_report_card(
                            event.title.text,
                            event.text.text,
                            kind=event.kind,
                        )
                    )
                    self._emit_new_vault_markers(event.text.text)
            elif isinstance(event, ev.TurnResultEvent):
                self._flush_pending_tool_calls()
                text = event.text.text
                if event.failed:
                    self._flush_stream_buffer()
                    self._update_stream_live()
                    self._streamed_text = ""
                    if text:
                        source = (
                            "guard"
                            if text.lower().startswith(("loop guard", "guard:"))
                            else "session"
                        )
                        self._write_block(
                            render.render_warning_card(
                                source, text, level="error"
                            )
                        )
                        self._emit_new_vault_markers(text)
                elif event.streamed:
                    if self._stream_buffer:
                        self._flush_stream_buffer(text)
                    elif (
                        text
                        and self._streamed_text
                        and text != self._streamed_text
                    ):
                        # e.g. escalation/plan notice already rendered elsewhere.
                        self._write_block(
                            render.render_warning_card("catatan", text)
                        )
                    self._streamed_text = ""
                else:
                    if self._stream_buffer:
                        self._flush_stream_buffer(text or None)
                    elif text and text != self._streamed_text:
                        self._write_assistant(text)
                        self._emit_new_vault_markers(text)
                    self._streamed_text = ""
            elif isinstance(event, ev.StartupErrorEvent):
                self._write_block(
                    render.Block(
                        render.render_startup_error(event.text.text),
                        accent=render.RED,
                        bg=render.PANEL,
                        bar=1,
                        gap_before=True,
                    )
                )

        def _update_inspector_widget(self) -> None:
            try:
                self.query_one("#inspector-pane", Static).update(
                    render.render_inspector(self.state, self._inspector_tab)
                )
            except NoMatches:
                pass

        def _current_width(self) -> int:
            width = int(self._layout_width or 0)
            return width if width > 0 else 120

        def _render_state_widgets(self) -> None:
            state = self.state
            spinner = self._spinner_frame()
            elapsed = self._elapsed_seconds()
            width = self._current_width()
            self.query_one("#top-bar", Static).update(
                render.render_top_bar(state, width=width)
            )
            self.query_one("#rail-pane", Static).update(
                render.render_timeline(state)
            )
            self.query_one("#rail-strip", Static).update(
                render.render_rail_strip(
                    state, spinner=spinner, elapsed_seconds=elapsed
                )
            )
            self.query_one("#inspector-pane", Static).update(
                render.render_inspector(state, self._inspector_tab)
            )
            self.query_one("#transcript-footer", Static).update(
                render.render_footer_text(
                    state,
                    spinner=spinner,
                    elapsed_seconds=elapsed,
                    width=max(24, self._current_width() - 4),
                )
            )
            self.query_one("#composer-head", Static).update(
                render.render_composer_header(state)
            )
            self.query_one("#status-bar", Static).update(
                render.render_status_bar(
                    state,
                    spinner=spinner,
                    elapsed_seconds=elapsed,
                    width=width,
                )
            )
            self._update_palette_widget()

        # --- text builders (pure, testable) ------------------------------
        def _top_bar_text(self) -> str:
            return str(
                render.render_top_bar(self.state, width=self._current_width())
            )

        def _rail_text(self) -> str:
            return str(render.render_timeline(self.state))

        def _compact_rail_text(self) -> str:
            return str(
                render.render_rail_strip(
                    self.state,
                    spinner=self._spinner_frame(),
                    elapsed_seconds=self._elapsed_seconds(),
                )
            )

        def _inspector_text(self) -> str:
            return str(render.render_inspector(self.state, self._inspector_tab))

        def _status_bar_text(self) -> str:
            return str(
                render.render_status_bar(
                    self.state,
                    spinner=self._spinner_frame(),
                    elapsed_seconds=self._elapsed_seconds(),
                    width=self._current_width(),
                )
            )

        def _palette_text(self) -> str:
            return str(
                render.render_palette(
                    self.palette_items,
                    self.palette_index,
                    self.palette_query,
                    max_items=5,
                )
            )

        def _footer_text(self) -> str:
            return str(
                render.render_footer_text(
                    self.state,
                    spinner=self._spinner_frame(),
                    elapsed_seconds=self._elapsed_seconds(),
                    width=max(24, self._current_width() - 4),
                )
            )

        def _composer_head_text(self) -> str:
            return str(render.render_composer_header(self.state))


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
