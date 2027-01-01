"""Delta Cockpit Textual app (FR-32 Tahap A).

The app owns a dedicated worker thread that creates, uses and closes exactly
one :class:`HarnessSession`.  All session work (including SQLite access)
stays on that thread; events are queued through a thread-safe adapter and
rendered on the UI thread.  Confirmation requests are always denied in this
stage.
"""

from __future__ import annotations

import asyncio
import dataclasses
import queue
import re
import threading
import time
from pathlib import Path
from typing import Any, Callable

from rich.text import Text

from delta_harness import onboarding
from delta_harness.auth import register_config_secrets, resolve_auth_entry
from delta_harness.compiler.vault import LocalTokenVault, ScrubbedText
from delta_harness.config import (
    ConfigError,
    HARNESS_CONFIG_FILENAMES,
    PACKAGE_DEFAULT_CONFIG,
    harness_home,
    load_config,
    resolve_config,
    save_tui_preferences,
    tui_preferences,
)
from delta_harness.slash_commands import parse_slash_command
from delta_harness.tui import adapter as tui_adapter
from delta_harness.tui import events as ev
from delta_harness.tui import keymap as keymap_mod
from delta_harness.tui import palette as palette_mod
from delta_harness.tui import render
from delta_harness.tui import search as search_mod
from delta_harness.tui.mascot import render_inline_mascot
from delta_harness.tui.confirmation import (
    CONFIRM_KIND_PROTECTED_PATH,
    CONFIRM_KIND_SHELL,
    ConfirmationRequest,
    parse_confirmation_request,
)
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
    from textual.containers import (
        Container,
        Horizontal,
        HorizontalScroll,
        Vertical,
        VerticalScroll,
    )
    from textual.css.query import NoMatches
    from textual.screen import ModalScreen
    from textual.widgets import Button, Input, RichLog, Static, TextArea

    _TEXTUAL_AVAILABLE = True
except Exception:  # pragma: no cover - exercised only without the extra
    App = object  # type: ignore[assignment,misc]
    ComposeResult = Any  # type: ignore[misc,assignment]
    Binding = Any  # type: ignore[assignment,misc]
    Button = object  # type: ignore[assignment,misc]
    Container = object  # type: ignore[assignment,misc]
    Horizontal = object  # type: ignore[assignment,misc]
    HorizontalScroll = object  # type: ignore[assignment,misc]
    Input = object  # type: ignore[assignment,misc]
    ModalScreen = object  # type: ignore[assignment,misc]
    RichLog = object  # type: ignore[assignment,misc]
    Static = object  # type: ignore[assignment,misc]
    TextArea = object  # type: ignore[assignment,misc]
    Vertical = object  # type: ignore[assignment,misc]
    VerticalScroll = object  # type: ignore[assignment,misc]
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


@dataclasses.dataclass
class _PendingConfirmation:
    request: ConfirmationRequest
    event: threading.Event = dataclasses.field(default_factory=threading.Event)
    decision: bool = False
    answered: bool = False


@dataclasses.dataclass
class ChipDetail:
    """Click-to-expand detail payload attached to a compact transcript chip."""

    title: str
    subtitle: str
    body: Text
    kind: str = "tool"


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
        confirm_handler: Callable[[str], bool] | None = None,
        confirm_cancel: Callable[[], None] | None = None,
        mode: str | None = None,
    ) -> None:
        self.config_path = Path(config_path).resolve()
        self.workspace = workspace
        self.model_override = model_override
        self.session_id = session_id
        self.client = client
        self.adapter = adapter
        self.ledger_path = ledger_path
        self.usage_db_path = usage_db_path
        self.mode = mode
        self._confirm_handler = confirm_handler
        self._confirm_cancel = confirm_cancel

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

    def _confirm(self, prompt: str) -> bool:
        handler = self._confirm_handler
        if handler is None or self._closing:
            return False
        try:
            return bool(handler(prompt))
        except Exception:
            return False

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
                confirm_fn=self._confirm,
                interactive=True,
                session_id=self.session_id,
                ledger_path=self.ledger_path,
                usage_db_path=self.usage_db_path,
                stream=True,
                event_hook=self.adapter,
                mode=self.mode,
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
                    if len(payload) == 3:
                        fn, result, use_thread = payload
                    else:
                        fn, result = payload
                        use_thread = False
                    try:
                        value = (
                            await asyncio.to_thread(fn)
                            if use_thread
                            else fn()
                        )
                        result.put((True, value))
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
        cancel = getattr(self, "_confirm_cancel", None)
        if callable(cancel):
            try:
                cancel()
            except Exception:
                pass
        loop = self._loop
        if loop is None:
            return
        try:
            loop.call_soon_threadsafe(self._cancel_current_on_loop)
        except RuntimeError:
            pass

    # --- called from UI thread; all session access stays on worker ---------
    def _call(
        self,
        fn: Callable[[], Any],
        *,
        timeout: float = 30.0,
        use_thread: bool = False,
    ) -> Any:
        if self._startup_error is not None or not self._thread.is_alive():
            raise RuntimeError(
                self._startup_error or "session worker is not running"
            )
        result: queue.SimpleQueue[tuple[bool, Any]] = queue.SimpleQueue()
        payload: tuple[Any, ...] = (
            (fn, result, True) if use_thread else (fn, result)
        )
        self._requests.put(("call", payload))
        self._wake()
        try:
            ok, value = result.get(timeout=timeout)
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
        return self._call(
            lambda: tui_adapter.collect_inspector_snapshot(self.session)
        )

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
        session = self.session
        vault = getattr(session, "vault", None)
        if vault is None:
            vault = LocalTokenVault(
                include_repo_git_shas=False, include_lockfile_hashes=False
            )
        self.adapter(
            tui_adapter.make_warning_event(
                vault, _scrub(vault, text), source="cockpit", transient=True
            )
        )

    def command(self, raw: str) -> None:
        self._requests.put(("command", raw.strip()))
        self._wake()

    def connect_credential(
        self,
        provider: str | None,
        auth_name: str | None,
        api_key: str,
        base_url: str | None = None,
    ) -> str:
        """Save a credential on the worker thread without printing the key."""

        def run() -> str:
            session = self.session
            if session is None:
                return "Session belum siap."
            try:
                text = session.connect_auth(
                    provider,
                    api_key=api_key,
                    auth_name=auth_name,
                    base_url=base_url,
                    choose_model=False,
                    apply_config=False,
                )
            except Exception as exc:
                text = f"Connect gagal: {exc}"
            try:
                text = session.vault.scrub(text).text
                session._emit_warning_event(text, source="connect", level="warning")
            except Exception:
                pass
            return text

        return self._call(run)

    def connect_providers(self) -> list[dict[str, Any]]:
        """Return scrubbed provider choices (existing, presets, custom)."""

        def run() -> list[dict[str, Any]]:
            session = self.session
            if session is None:
                return []
            vault = session.vault
            rows: list[dict[str, Any]] = []
            for choice in onboarding.list_provider_choices(session.config):
                rows.append(
                    {
                        "name": vault.scrub(choice.name).text,
                        "kind": choice.kind,
                        "protocol": vault.scrub(choice.protocol or "").text,
                        "base_url": vault.scrub(choice.base_url or "").text,
                    }
                )
            return rows

        return self._call(run)

    def connect_context(
        self,
        provider: str | None,
        auth_name: str | None,
        *,
        protocol: str | None = None,
        custom: bool = False,
    ) -> dict[str, Any]:
        """Resolve provider/base_url/auth name/model context on the worker."""

        def run() -> dict[str, Any]:
            session = self.session
            if session is None:
                return {}
            try:
                target = str(provider or "").strip()
                if not target:
                    return {}
                try:
                    base_url = onboarding.resolve_connect_base_url_prefill(
                        session.config, target, custom=custom
                    )
                except Exception:
                    base_url = ""
                resolved_auth = onboarding.resolve_auth_name(
                    session.config, target, auth_name
                )
                official_url = onboarding.resolve_official_base_url(
                    session.config, target, custom=custom
                )
                warning = (
                    onboarding.url_warning(target, base_url, official_url)
                    if base_url
                    else None
                )
                resolved_protocol = str(protocol or "").strip() or (
                    onboarding.provider_protocol_for(session.config, target)
                )
                existing_model = ""
                models_cfg = session.config.get("models")
                if isinstance(models_cfg, dict):
                    for role_name in ("executor", "planner"):
                        role_cfg = models_cfg.get(role_name)
                        if (
                            isinstance(role_cfg, dict)
                            and role_cfg.get("id")
                            and str(role_cfg.get("provider") or "") == target
                        ):
                            existing_model = str(role_cfg["id"])
                            break
                return {
                    "provider": target,
                    "auth_name": resolved_auth,
                    "base_url": base_url,
                    "protocol": resolved_protocol,
                    "official_url": official_url,
                    "warning": warning,
                    "existing_model": existing_model,
                }
            except Exception:
                return {}

        return self._call(run)

    def connect_key_usable(
        self,
        provider: str,
        auth_name: str,
        base_url: str,
    ) -> bool:
        """Return True when the existing bound key may be kept for this URL."""

        def run() -> bool:
            session = self.session
            if session is None:
                return False
            try:
                return onboarding.existing_key_usable(
                    session.config, provider, auth_name, base_url
                )
            except Exception:
                return False

        return self._call(run)

    def connect_secret(self, auth_name: str, base_url: str) -> str:
        """Resolve an existing bound credential for model fetching only."""

        def run() -> str:
            try:
                return resolve_auth_entry(auth_name, base_url)
            except Exception:
                return ""

        return self._call(run)

    def apply_connect(
        self,
        provider: str | None,
        auth_name: str | None,
        model_id: str | None,
        base_url: str | None = None,
        protocol: str | None = None,
    ) -> str:
        """Apply provider/auth/model config on the worker thread."""

        def run() -> str:
            session = self.session
            if session is None:
                return "Session belum siap."
            try:
                text = session.apply_connect(
                    provider,
                    auth_name,
                    model_id=model_id,
                    base_url=base_url,
                    protocol=protocol,
                    migration_decision=True,
                )
                if session.config_path is not None:
                    self.config_path = Path(session.config_path).resolve()
            except Exception as exc:
                text = f"Connect gagal: {exc}"
            try:
                text = session.vault.scrub(text).text
                session._emit_warning_event(text, source="connect", level="warning")
                session._emit_session_info_event()
            except Exception:
                pass
            return text

        return self._call(run)

    def list_models(self) -> list[dict[str, Any]]:
        """Return scrubbed model bindings for the model picker modal."""

        def run() -> list[dict[str, Any]]:
            session = self.session
            if session is None:
                return []
            vault = session.vault
            options = session.list_models()
            active_provider = getattr(
                getattr(session, "binding", None), "provider_key", ""
            )
            rows: list[dict[str, Any]] = []
            for option in options:
                provider = str(option.get("provider") or "")
                model_id = str(option.get("id") or "")
                rows.append(
                    {
                        "provider": vault.scrub(provider).text,
                        "id": vault.scrub(model_id).text,
                        "role": vault.scrub(str(option.get("role") or "")).text,
                        "active": model_id == session.active_model_id
                        and provider == active_provider,
                    }
                )
            return rows

        return self._call(run)

    def list_sessions(self) -> list[dict[str, Any]]:
        """Return existing ledger sessions (read-only) for the session picker."""

        def run() -> list[dict[str, Any]]:
            session = self.session
            if session is None:
                return []
            vault = session.vault
            rows = session.conn.execute(
                "SELECT session_id, active_mode, status, total_turns, updated_at "
                "FROM sessions ORDER BY updated_at DESC, session_id ASC LIMIT 30"
            ).fetchall()
            result: list[dict[str, Any]] = []
            for row in rows:
                session_id = str(row[0] or "")
                detail = (
                    f"{row[1] or '-'} · {int(row[3] or 0)} turn · "
                    f"{row[4] or '-'}"
                )
                result.append(
                    {
                        "session_id": vault.scrub(session_id).text,
                        "status": vault.scrub(str(row[2] or "")).text,
                        "detail": vault.scrub(detail).text,
                        "active": session_id == session.session_id,
                    }
                )
            return result

        return self._call(run)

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
        if name in {"/model", "/mode", "/effort"}:
            await self._handle_panel_command(name, text, session)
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

    async def _handle_panel_command(self, name: str, text: str, session: Any) -> None:
        """Run /model, /mode, /effort into dedicated panels, not transcript floods."""
        error_prefixes = (
            "Model tidak dapat diganti",
            "Model diganti tetapi config gagal",
            "Mode tidak dikenal",
            "Mode gagal diganti",
            "Effort tidak dapat diganti",
            "Format:",
        )
        try:
            seq_before = getattr(session, "_turn_result_seq", 0)
            result = await session.handle_slash_command(text)
            if result is None:
                await session.handle_user_message(text)
                return
            if getattr(session, "_turn_result_seq", 0) != seq_before:
                return
            result_text = str(result)
            title = {
                "/model": "Model",
                "/mode": "Mode",
                "/effort": "Effort",
            }.get(name, "Panel")
            kind = name.lstrip("/")
            if result_text.startswith(error_prefixes):
                try:
                    session._emit_warning_event(
                        result_text,
                        source=kind,
                        level="error",
                        transient=True,
                    )
                except TypeError:
                    session._emit_warning_event(
                        result_text, source=kind, level="error"
                    )
                return
            if name == "/mode":
                session._emit_session_info_event()
            if name == "/model":
                # Explicit /model <selection> reports are calm transient notices;
                # bare /model opens the clickable picker modal on the UI thread.
                self._emit_local_notice(result_text)
                return
            self.adapter(
                tui_adapter.make_report_event(
                    session.vault,
                    title=title,
                    text=result_text,
                    kind=kind,
                )
            )
        except asyncio.CancelledError:
            raise
        except BaseException as exc:  # pragma: no cover - defensive
            session._emit_warning_event(
                f"session error: {exc}", source="session", level="error"
            )

    def close(self) -> None:
        self._closing = True
        cancel = self._confirm_cancel
        if callable(cancel):
            try:
                cancel()
            except Exception:
                pass
        handler = self._confirm_handler
        cancel_handler = getattr(handler, "cancel_all", None)
        if callable(cancel_handler):
            try:
                cancel_handler()
            except Exception:
                pass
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

    class ClickablePill(Static):
        """Small one-line clickable pill with crisp hover feedback."""

        def __init__(
            self,
            content: Any = "",
            *,
            id: str | None = None,
            classes: str = "pill",
            action: str = "",
            payload: Any = None,
            markup: bool = False,
        ) -> None:
            super().__init__(content, id=id, classes=classes, markup=markup)
            self.action = str(action or "")
            self.payload = payload

        def on_click(self, event: Any) -> None:
            event.stop()
            try:
                app = self.app
            except Exception:
                return
            handler = getattr(app, "handle_pill_action", None)
            if callable(handler):
                handler(self.action, self.payload)

    class TopBar(Horizontal):
        """Single-line clickable top bar with hover pills."""

        def __init__(self, *, id: str | None = None) -> None:
            super().__init__(id=id)
            self._summary = Text("")
            self._segment_spans: list[tuple[int, int, str]] = []

        def compose(self) -> ComposeResult:  # type: ignore[valid-type]
            yield Static(
                Text("Δ DeltaHarness v0.5", style=f"bold {render.TEXT}"),
                id="top-brand",
                classes="pill",
                markup=False,
            )
            yield Static(Text("  ·  ", style=render.DIM), classes="pill-sep", markup=False)
            yield ClickablePill(
                Text("EXEC", style=f"bold {render.BG} on {render.CYAN}"),
                id="top-lane-pill",
                classes="pill",
                action="top_lane",
            )
            yield Static(Text("  ·  ", style=render.DIM), classes="pill-sep", markup=False)
            yield ClickablePill(
                Text("model tidak diketahui"),
                id="top-model-pill",
                classes="pill",
                action="top_model",
            )
            yield Static(Text("  ·  ", style=render.DIM), classes="pill-sep", markup=False)
            yield ClickablePill(
                Text("● belum terhubung"),
                id="top-gateway-pill",
                classes="pill",
                action="top_gateway",
            )

        def render(self) -> Any:
            # Preserve legacy ``str(top_bar.render())`` text assertions while
            # the real clickable pills are rendered as child widgets.  Keep
            # the parent text invisible (same fg/bg) so no ghost copy shows
            # behind the children.
            plain = self._summary.plain if isinstance(self._summary, Text) else str(self._summary)
            return Text(plain, style=f"{render.BG} on {render.BG}")

        def update_state(self, state: CockpitState, *, width: int | None = None) -> None:
            summary = render.render_top_bar(state, width=width)
            self._summary = summary
            plain = summary.plain
            self._segment_spans = []
            badge = render.lane_badge(state)
            model = render._model_segment(state)
            router_text, router_style = render._router_segment(state)
            for kind, token in (
                ("top_lane", badge),
                ("top_model", model),
                ("top_gateway", f"● {router_text}"),
            ):
                if not token:
                    continue
                index = plain.find(token)
                if index >= 0:
                    self._segment_spans.append((index, index + len(token), kind))
            try:
                lane = self.query_one("#top-lane-pill", ClickablePill)
                is_plan = badge == "PLAN"
                lane.set_class(is_plan, "plan")
                lane.update(
                    Text(
                        badge,
                        style=(
                            f"bold {render.BG} on {render.YELLOW}"
                            if is_plan
                            else f"bold {render.BG} on {render.CYAN}"
                        ),
                    )
                )
                self.query_one("#top-model-pill", ClickablePill).update(
                    Text(model, style=render.MUTED)
                )
                gateway = self.query_one("#top-gateway-pill", ClickablePill)
                gateway.update(Text(f"● {router_text}", style=router_style))
            except Exception:
                pass
            self.refresh()

        def _dispatch_column(self, col: int) -> bool:
            for adjusted in (col, col + 2):
                for start, end, kind in self._segment_spans:
                    if start <= adjusted < end:
                        try:
                            app = self.app
                        except Exception:
                            return False
                        handler = getattr(app, "handle_pill_action", None)
                        if callable(handler):
                            handler(kind, None)
                            return True
            return False

        def on_click(self, event: Any) -> None:
            try:
                col = int(event.screen_x) - int(self.content_region.x)
            except Exception:
                return
            if self._dispatch_column(col):
                event.stop()

    class StatusBar(Horizontal):
        """Single-line clickable status bar (ctx/cache/est/vault/session)."""

        def __init__(self, *, id: str | None = None) -> None:
            super().__init__(id=id)
            self._summary = Text("")
            self._segment_spans: list[tuple[int, int, str]] = []

        def compose(self) -> ComposeResult:  # type: ignore[valid-type]
            yield ClickablePill("ctx tidak diketahui", id="status-ctx", classes="pill", action="status_ctx")
            yield Static(Text("  ·  ", style=render.DIM), classes="pill-sep", markup=False)
            yield ClickablePill("cache tidak diketahui", id="status-cache", classes="pill", action="status_cache")
            yield Static(Text("  ·  ", style=render.DIM), classes="pill-sep", markup=False)
            yield ClickablePill("est Rp tidak diketahui", id="status-est", classes="pill", action="status_usage")
            yield Static(Text("  ·  ", style=render.DIM), classes="pill-sep", markup=False)
            yield ClickablePill("vault 0", id="status-vault", classes="pill", action="status_vault")
            yield Static(Text("  ·  ", style=render.DIM), classes="pill-sep", markup=False)
            yield ClickablePill("sesi tidak diketahui", id="status-session", classes="pill", action="status_session")
            yield Static(Text("  ·  ", style=render.DIM), id="status-busy-sep", classes="pill-sep", markup=False)
            yield ClickablePill("", id="status-busy", classes="pill", action="status_busy")

        def render(self) -> Any:
            plain = self._summary.plain if isinstance(self._summary, Text) else str(self._summary)
            return Text(plain, style=f"{render.BG} on {render.BG}")

        def update_state(
            self,
            state: CockpitState,
            *,
            spinner: str = "|",
            elapsed_seconds: float | None = None,
            width: int | None = None,
            now: float | None = None,
        ) -> None:
            summary = render.render_status_bar(
                state,
                spinner=spinner,
                elapsed_seconds=elapsed_seconds,
                width=width,
                now=now,
            )
            self._summary = summary
            plain = summary.plain
            self._segment_spans = []
            ctx_text, ctx_style = render._context_segment(state)
            cache_text, _cache_style = render._status_cache_segment(state, now=now)
            cache_plain = cache_text.plain
            cost_text, cost_style = render._status_cost(state)
            vault_text = f"vault {len(state.secret_handles or [])}"
            session_text = render._session_segment(state)
            latency = (
                f"{spinner or '|'} bekerja "
                f"{(0.0 if elapsed_seconds is None else max(0.0, float(elapsed_seconds))):.1f}s  Esc batalkan"
            )
            for kind, token in (
                ("status_ctx", ctx_text),
                ("status_cache", cache_plain),
                ("status_usage", cost_text),
                ("status_vault", vault_text),
                ("status_session", session_text),
            ):
                if not token:
                    continue
                index = plain.find(token)
                if index >= 0:
                    self._segment_spans.append((index, index + len(token), kind))
            try:
                self.query_one("#status-ctx", ClickablePill).update(
                    Text.assemble((ctx_text, ctx_style))
                )
                self.query_one("#status-cache", ClickablePill).update(cache_text)
                self.query_one("#status-est", ClickablePill).update(
                    Text(cost_text, style=cost_style)
                )
                self.query_one("#status-vault", ClickablePill).update(
                    Text(
                        vault_text,
                        style=render.ACCENT if state.secret_handles else render.DIM,
                    )
                )
                self.query_one("#status-session", ClickablePill).update(
                    Text(session_text, style=render.DIM)
                )
                busy = self.query_one("#status-busy", ClickablePill)
                sep = self.query_one("#status-busy-sep", Static)
                if state.busy:
                    busy.update(Text(latency, style=f"bold {render.CYAN}"))
                    busy.display = True
                    sep.display = True
                else:
                    busy.update(Text(""))
                    busy.display = False
                    sep.display = False
            except Exception:
                pass
            self.refresh()

        def _dispatch_column(self, col: int) -> bool:
            for adjusted in (col, col + 2):
                for start, end, kind in self._segment_spans:
                    if start <= adjusted < end:
                        try:
                            app = self.app
                        except Exception:
                            return False
                        handler = getattr(app, "handle_pill_action", None)
                        if callable(handler):
                            handler(kind, None)
                            return True
            return False

        def on_click(self, event: Any) -> None:
            try:
                col = int(event.screen_x) - int(self.content_region.x)
            except Exception:
                return
            if self._dispatch_column(col):
                event.stop()

    class HintBar(Horizontal):
        """Clickable composer hint chips."""

        def __init__(self, *, id: str | None = None) -> None:
            super().__init__(id=id)
            self._summary = render.render_composer_hint()

        def compose(self) -> ComposeResult:  # type: ignore[valid-type]
            yield Static(Text("enter kirim", style=render.DIM), classes="hint-static", markup=False)
            yield Static(Text("  ·  ", style=render.DIM), classes="hint-static", markup=False)
            yield ClickablePill(
                Text("/ commands", style=f"bold {render.ACCENT}"),
                id="hint-commands",
                classes="hint-chip",
                action="hint_commands",
            )
            yield Static(Text("  ·  ", style=render.DIM), classes="hint-static", markup=False)
            yield ClickablePill(
                Text("ctrl+b sidebar", style=render.MUTED),
                id="hint-sidebar",
                classes="hint-chip",
                action="hint_sidebar",
            )
            yield Static(Text("  ·  ", style=render.DIM), classes="hint-static", markup=False)
            yield ClickablePill(
                Text("esc overlay", style=render.MUTED),
                id="hint-esc",
                classes="hint-chip",
                action="hint_esc",
            )

        def render(self) -> Any:
            plain = self._summary.plain if isinstance(self._summary, Text) else str(self._summary)
            return Text(plain, style=f"{render.COMPOSER_BG} on {render.COMPOSER_BG}")

        def on_click(self, event: Any) -> None:
            try:
                col = int(event.screen_x) - int(self.content_region.x)
                line = str(render.render_composer_hint().plain)
            except Exception:
                return
            for adjusted in (col, col + 2):
                for token, kind in (
                    ("/ commands", "hint_commands"),
                    ("ctrl+b sidebar", "hint_sidebar"),
                    ("esc overlay", "hint_esc"),
                ):
                    start = line.find(token)
                    if start >= 0 and start <= adjusted < start + len(token):
                        try:
                            app = self.app
                        except Exception:
                            return
                        handler = getattr(app, "handle_pill_action", None)
                        if callable(handler):
                            handler(kind, None)
                        event.stop()
                        return

    class FooterBar(Horizontal):
        """Calm transcript footer with clickable hint chips (no box glyph)."""

        def __init__(self, *, id: str | None = None) -> None:
            super().__init__(id=id)
            self._summary = Text("")

        def compose(self) -> ComposeResult:  # type: ignore[valid-type]
            yield Static(Text(""), id="footer-status", classes="footer-status", markup=False)
            yield Static(Text("  ·  ", style=render.DIM), id="footer-sep", classes="hint-static", markup=False)
            yield ClickablePill(
                Text("/ commands", style=render.MUTED),
                id="footer-commands",
                classes="hint-chip",
                action="hint_commands",
            )
            yield Static(Text("  ·  ", style=render.DIM), classes="hint-static", markup=False)
            yield ClickablePill(
                Text("ctrl+b sidebar", style=render.MUTED),
                id="footer-sidebar",
                classes="hint-chip",
                action="hint_sidebar",
            )
            yield Static(Text("  ·  ", style=render.DIM), classes="hint-static", markup=False)
            yield ClickablePill(
                Text("esc overlay", style=render.MUTED),
                id="footer-esc",
                classes="hint-chip",
                action="hint_esc",
            )

        def render(self) -> Any:
            plain = self._summary.plain if isinstance(self._summary, Text) else str(self._summary)
            return Text(plain, style=f"{render.BG} on {render.BG}")

        def update_state(
            self,
            state: CockpitState,
            *,
            spinner: str = "|",
            elapsed_seconds: float | None = None,
            width: int | None = None,
        ) -> None:
            self._summary = render.render_footer_text(
                state,
                spinner=spinner,
                elapsed_seconds=elapsed_seconds,
                width=width,
            )
            try:
                self.query_one("#footer-status", Static).update(self._summary)
            except Exception:
                pass
            self.refresh()

    class PaletteRow(Static):
        """One clickable slash-command row inside the floating palette."""

        def __init__(self, *, id: str | None = None) -> None:
            super().__init__(Text(""), id=id, classes="palette-row", markup=False)
            self.command: PaletteCommand | None = None
            self.item_index = -1

        def update_row(self, command: PaletteCommand, selected: bool, item_index: int) -> None:
            self.command = command
            self.item_index = int(item_index)
            line = Text()
            if selected:
                line.append("▸ ", style=f"bold {render.ACCENT}")
                line.append(f"{command.name:<13}", style=f"bold {render.TEXT}")
                line.append(f"{command.description:<52}", style=render.TEXT)
                self.add_class("selected")
            else:
                line.append("  ", style=render.MUTED)
                line.append(f"{command.name:<13}", style=render.MUTED)
                line.append(f"{command.description:<52}", style=render.DIM)
                self.remove_class("selected")
            self.update(line)

        def on_click(self, event: Any) -> None:
            event.stop()
            if self.command is None:
                return
            try:
                app = self.app
            except Exception:
                return
            handler = getattr(app, "activate_palette_command", None)
            if callable(handler):
                handler(self.command)

        def on_enter(self, event: Any) -> None:
            if self.command is None or self.item_index < 0:
                return
            try:
                app = self.app
            except Exception:
                return
            handler = getattr(app, "hover_palette_command", None)
            if callable(handler):
                handler(self.command)

    class PalettePopover(Vertical):
        """Floating clickable ``/`` slash-command popover."""

        def __init__(self, *, id: str | None = None, max_items: int = 8) -> None:
            super().__init__(id=id)
            self._max_items = int(max_items)
            self._summary = Text("")

        def compose(self) -> ComposeResult:  # type: ignore[valid-type]
            yield Static(Text(""), id="palette-header", markup=False)
            yield Static(Text(""), id="palette-prev", markup=False)
            for slot in range(self._max_items):
                yield PaletteRow(id=f"palette-row-{slot}")
            yield Static(Text(""), id="palette-more", markup=False)

        def render(self) -> Any:
            # Legacy tests read the rendered summary text from #palette.
            plain = self._summary.plain if isinstance(self._summary, Text) else str(self._summary)
            return Text(plain, style=f"{render.BG} on {render.BG}")

        def on_click(self, event: Any) -> None:
            # Tolerate a click on the header row (border-offset clicks) by
            # activating the first visible command row.
            try:
                app = self.app
            except Exception:
                return
            for slot in range(self._max_items):
                try:
                    row = self.query_one(f"#palette-row-{slot}", PaletteRow)
                except Exception:
                    continue
                if row.display and row.command is not None:
                    handler = getattr(app, "activate_palette_command", None)
                    if callable(handler):
                        handler(row.command)
                    event.stop()
                    return

        def update_palette(
            self,
            items: list[PaletteCommand],
            selected_index: int = 0,
            query: str = "",
            *,
            max_items: int = 8,
            visible: bool = True,
        ) -> None:
            self._max_items = int(max_items)
            if not visible:
                self._summary = Text("")
                try:
                    self.query_one("#palette-header", Static).update(Text(""))
                    self.query_one("#palette-prev", Static).update(Text(""))
                    self.query_one("#palette-more", Static).update(Text(""))
                    for slot in range(self._max_items):
                        row = self.query_one(f"#palette-row-{slot}", PaletteRow)
                        row.command = None
                        row.item_index = -1
                        row.display = False
                except Exception:
                    pass
                return
            self._summary = render.render_palette(
                items, selected_index, query, max_items=max_items
            )
            total = len(items)
            bounded = max(0, min(int(selected_index), total - 1)) if total else 0
            start = 0
            end = total
            if max_items > 0 and total > max_items:
                start = max(0, min(bounded - (max_items // 2), total - max_items))
                end = start + max_items
            try:
                header = self.query_one("#palette-header", Static)
                header.update(
                    Text.assemble(
                        ("SLASH COMMANDS", f"bold {render.ACCENT}"),
                        ("  ↑↓ pilih · enter jalankan · esc tutup", render.DIM),
                    )
                )
                prev = self.query_one("#palette-prev", Static)
                if start > 0:
                    prev.update(Text(f"  ... {start} perintah sebelumnya", style=render.DIM))
                    prev.display = True
                else:
                    prev.update(Text(""))
                    prev.display = False
                for slot in range(self._max_items):
                    row = self.query_one(f"#palette-row-{slot}", PaletteRow)
                    if slot < max_items and start + slot < end:
                        index = start + slot
                        row.update_row(items[index], index == bounded, index)
                        row.display = True
                    else:
                        row.command = None
                        row.item_index = -1
                        row.display = False
                more = self.query_one("#palette-more", Static)
                if not total:
                    more.update(Text("  Tidak ada perintah yang cocok.", style=render.DIM))
                    more.display = True
                elif end < total:
                    more.update(Text(f"  ... {total - end} perintah berikutnya", style=render.DIM))
                    more.display = True
                else:
                    more.update(Text(""))
                    more.display = False
            except Exception:
                pass
            self.refresh()

    class HeroPanel(Static):
        """Welcome hero: mascot click winks/bounces; hint chips stay clickable."""

        def on_click(self, event: Any) -> None:
            event.stop()
            action = ""
            try:
                offset = event.get_content_offset(self)
            except Exception:
                offset = None
            if offset is not None and int(offset.y) == 3:
                try:
                    rendered = self.render()
                    plain = str(getattr(rendered, "plain", rendered))
                    lines = plain.splitlines()
                    line = lines[3] if len(lines) > 3 else ""
                    col = int(offset.x)
                    for token, kind in (
                        ("/ commands", "hint_commands"),
                        ("ctrl+b sidebar", "hint_sidebar"),
                        ("esc overlay", "hint_esc"),
                    ):
                        start = line.find(token)
                        if start >= 0 and start <= col < start + len(token):
                            action = kind
                            break
                except Exception:
                    action = ""
            try:
                app = self.app
            except Exception:
                return
            if action:
                handler = getattr(app, "handle_pill_action", None)
                if callable(handler):
                    handler(action, None)
                return
            handler = getattr(app, "handle_mascot_click", None)
            if callable(handler):
                handler()

    class MascotBadge(Static):
        """Compact composer mascot; clicking it winks without stealing focus."""

        def on_click(self, event: Any) -> None:
            event.stop()
            try:
                app = self.app
            except Exception:
                return
            handler = getattr(app, "handle_mascot_click", None)
            if callable(handler):
                handler()

    class TranscriptPane(RichLog):
        """RichLog with compact tool/receipt chips mapped to click regions."""

        def __init__(self, **kwargs: Any) -> None:
            super().__init__(**kwargs)
            self._chip_regions: list[tuple[int, int, ChipDetail]] = []

        def clear(self) -> Any:
            self._chip_regions.clear()
            return super().clear()

        def write_chip(self, block: Any, chip: ChipDetail) -> None:
            old_total = int(getattr(self, "_start_line", 0)) + len(self.lines)
            self.write(block, expand=True)
            new_total = int(getattr(self, "_start_line", 0)) + len(self.lines)
            if new_total > old_total and getattr(self, "_size_known", True):
                self._chip_regions.append((old_total, new_total, chip))

        def chip_at_line(self, line_index: int) -> ChipDetail | None:
            for start, end, chip in reversed(self._chip_regions):
                if start <= line_index < end:
                    return chip
            return None

        def on_click(self, event: Any) -> None:
            try:
                offset = event.get_content_offset(self)
            except Exception:
                offset = None
            if offset is None:
                return
            line_index = (
                int(float(getattr(self, "scroll_y", 0) or 0))
                + int(offset.y)
                + int(getattr(self, "_start_line", 0))
            )
            chip = self.chip_at_line(line_index)
            if chip is None:
                return
            event.stop()
            try:
                app = self.app
            except Exception:
                return
            handler = getattr(app, "open_chip_detail", None)
            if callable(handler):
                handler(chip)

    class InspectorTab(Static):
        """Single clickable inspector tab chip."""

        def __init__(self, label: str, *, id: str | None = None) -> None:
            super().__init__(Text(label), id=id, classes="inspector-tab", markup=False)
            self.tab_label = str(label)

        def on_click(self, event: Any) -> None:
            event.stop()
            try:
                app = self.app
            except Exception:
                return
            handler = getattr(app, "set_inspector_tab", None)
            if callable(handler):
                handler(self.tab_label)

    class InspectorPane(VerticalScroll):
        """Read-only scrollable inspector with real clickable tab widgets."""

        def __init__(
            self,
            content: Any = "",
            *,
            id: str | None = None,
            markup: bool = False,
        ) -> None:
            super().__init__(id=id)
            self._content_text: Any = "" if content is None else content
            self._markup = bool(markup)
            self._active_tab = "Kapsul"

        def compose(self) -> ComposeResult:  # type: ignore[valid-type]
            yield Static(
                Text.assemble(
                    ("DELTA INSPECTOR", f"bold {render.CYAN}"),
                    ("  ·  read-only", render.MUTED),
                ),
                id="inspector-header",
                markup=False,
            )
            with HorizontalScroll(id="inspector-tabs"):
                for label in render.INSPECTOR_ALL_TABS:
                    yield InspectorTab(
                        label, id=f"inspector-tab-{label.lower()}"
                    )
            yield Static("", id="inspector-content", markup=False)

        def render(self) -> Any:
            # Preserve the historical ``pane.render()`` text accessor while the
            # real content lives in the scrollable children widgets.  Draw the
            # parent copy invisibly so legacy text cannot ghost behind the body.
            plain = (
                self._content_text.plain
                if isinstance(self._content_text, Text)
                else str(self._content_text)
            )
            return Text(plain, style=f"{render.SIDEBAR_BG} on {render.SIDEBAR_BG}")

        def _update_tabs(self) -> None:
            for label in render.INSPECTOR_ALL_TABS:
                try:
                    tab = self.query_one(
                        f"#inspector-tab-{label.lower()}", InspectorTab
                    )
                except Exception:
                    continue
                if label == self._active_tab:
                    tab.add_class("active")
                    try:
                        tab.scroll_visible(animate=False)
                    except Exception:
                        pass
                else:
                    tab.remove_class("active")

        def set_state(
            self,
            state: CockpitState,
            active_tab: str = "Kapsul",
            *,
            reset_scroll: bool = False,
        ) -> None:
            active = render.normalize_inspector_tab(active_tab)
            self._active_tab = active
            self._content_text = render.render_inspector(state, active)
            try:
                self.query_one("#inspector-content", Static).update(
                    render.render_inspector_body(state, active)
                )
            except Exception:
                pass
            self._update_tabs()
            if reset_scroll:
                try:
                    self.scroll_home(animate=False)
                except Exception:
                    pass

        def set_content(self, content: Any, *, reset_scroll: bool = False) -> None:
            self._content_text = "" if content is None else content
            try:
                self.query_one("#inspector-content", Static).update(
                    self._content_text
                )
            except Exception:
                pass
            if reset_scroll:
                try:
                    self.scroll_home(animate=False)
                except Exception:
                    pass

        def on_click(self, event: Any) -> None:
            try:
                region = self.content_region
                row = (
                    int(event.screen_y)
                    - int(region.y)
                    + int(getattr(self, "scroll_y", 0) or 0)
                )
                col = (
                    int(event.screen_x)
                    - int(region.x)
                    + int(getattr(self, "scroll_x", 0) or 0)
                )
            except Exception:
                try:
                    offset = event.get_content_offset(self)
                except Exception:
                    offset = None
                if offset is None:
                    return
                row, col = offset.y, offset.x
            try:
                app = self.app
            except Exception:
                return
            if hasattr(app, "handle_inspector_click"):
                app.handle_inspector_click(row, col)
            event.stop()

    class ConfirmationModal(ModalScreen[bool]):
        """Default-deny confirmation modal for shell/protected-path tools."""

        BINDINGS = [
            Binding("escape", "deny", "Tolak", priority=True),
            Binding("enter", "submit_enter", "Tolak", show=False, priority=True),
        ]

        def __init__(
            self,
            request: ConfirmationRequest,
            *,
            header: Text | None = None,
            detail: Text | None = None,
            meta: Text | None = None,
        ) -> None:
            super().__init__()
            self.request = request
            self._header = header
            self._detail = detail
            self._meta = meta
            self._decided = False

        def compose(self) -> ComposeResult:  # type: ignore[valid-type]
            header = (
                self._header
                if self._header is not None
                else render.render_confirmation_header(self.request)
            )
            detail = (
                self._detail
                if self._detail is not None
                else render.render_confirmation_detail(self.request)
            )
            meta = (
                self._meta
                if self._meta is not None
                else render.render_confirmation_meta(self.request)
            )
            with Container(id="confirm-modal"):
                yield Static(header, id="confirm-header", markup=False)
                with VerticalScroll(id="confirm-scroll"):
                    yield Static(detail, id="confirm-detail", markup=False)
                yield Static(meta, id="confirm-meta", markup=False)
                with Horizontal(id="confirm-actions"):
                    yield Button(
                        "Tolak (Esc)",
                        id="confirm-deny",
                        variant="error",
                    )
                    yield Button(
                        "Izinkan sekali",
                        id="confirm-allow",
                        variant="default",
                    )

        def on_mount(self) -> None:
            # Default TOLAK: focus the deny button before any key arrives.
            try:
                self.set_focus(self.query_one("#confirm-deny", Button))
            except Exception:
                pass
            try:
                app = self.app
                if hasattr(app, "_on_modal_mounted"):
                    app._on_modal_mounted(self)
            except Exception:
                pass

        def _decide(self, approved: bool) -> None:
            if self._decided:
                return
            try:
                app = self.app
                if hasattr(app, "handle_modal_decision"):
                    app.handle_modal_decision(
                        self.request.request_id, bool(approved)
                    )
                    return
            except Exception:
                pass
            if self._decided:
                return
            self._decided = True
            try:
                self.dismiss(bool(approved))
            except Exception:
                pass

        def action_deny(self) -> None:
            self._decide(False)

        def action_submit_enter(self) -> None:
            # Spontaneous Enter lands on the default Tolak button; approval
            # requires deliberately moving focus to "Izinkan sekali" (or a
            # direct click) and the app-side ready check.
            allow_focused = False
            try:
                allow_focused = (
                    self.focused is self.query_one("#confirm-allow", Button)
                )
            except Exception:
                allow_focused = False
            self._decide(allow_focused)

        def on_button_pressed(self, event: Any) -> None:
            event.stop()
            button_id = str(getattr(event.button, "id", "") or "")
            self._decide(button_id == "confirm-allow")

    class ConnectProviderModal(ModalScreen[Any]):
        """Provider chooser for ``/connect`` with no implicit active default."""

        BINDINGS = [Binding("escape", "cancel", "Batal")]

        def __init__(self, *, choices: list[dict[str, Any]]) -> None:
            super().__init__()
            self.choices = list(choices)

        def compose(self) -> ComposeResult:  # type: ignore[valid-type]
            yield Static(
                "PILIH PROVIDER (wajib dipilih, tidak otomatis ke provider aktif)",
                id="connect-provider-header",
                markup=False,
            )
            lines = ["Provider tersedia:"]
            for index, choice in enumerate(self.choices, start=1):
                detail = str(choice.get("kind") or "").strip()
                base_url = str(choice.get("base_url") or "").strip()
                if base_url:
                    detail = f"{detail}, {base_url}" if detail else base_url
                suffix = f" ({detail})" if detail else ""
                lines.append(f"  {index}. {choice.get('name', '')}{suffix}")
            yield Static(
                "\n".join(lines),
                id="connect-provider-list",
                markup=False,
            )
            yield Static("", id="connect-provider-error", markup=False)
            yield Input(
                id="connect-provider-input",
                placeholder="nomor atau nama provider (mis. openrouter/custom)",
            )
            with Horizontal(id="connect-provider-actions"):
                yield Button("Batal (Esc)", id="connect-provider-cancel")
                yield Button("Lanjut", id="connect-provider-save", variant="primary")

        def on_mount(self) -> None:
            try:
                self.query_one("#connect-provider-input", Input).focus()
            except Exception:
                pass

        def _result(self) -> None:
            try:
                raw = str(
                    self.query_one("#connect-provider-input", Input).value or ""
                ).strip()
            except Exception:
                raw = ""
            error = self.query_one("#connect-provider-error", Static)
            if not raw:
                error.update("Pilih provider dulu (tidak ada pilihan otomatis).")
                return
            chosen = ""
            if raw.isdigit():
                index = int(raw)
                if 1 <= index <= len(self.choices):
                    chosen = str(self.choices[index - 1].get("name") or "")
            else:
                for choice in self.choices:
                    if str(choice.get("name") or "").lower() == raw.lower():
                        chosen = str(choice.get("name") or "")
                        break
            if not chosen:
                error.update(
                    f"Provider {raw!r} tidak dikenal; pilih nomor dari daftar."
                )
                return
            self.dismiss({"provider": chosen})

        def on_input_submitted(self, event: Any) -> None:
            event.stop()
            self._result()

        def on_button_pressed(self, event: Any) -> None:
            event.stop()
            if str(getattr(event.button, "id", "")) == "connect-provider-save":
                self._result()
            else:
                self.dismiss(None)

        def action_cancel(self) -> None:
            self.dismiss(None)

    class ConnectCustomModal(ModalScreen[Any]):
        """Custom provider name/type prompt (openai-compatible/anthropic)."""

        BINDINGS = [Binding("escape", "cancel", "Batal")]

        def compose(self) -> ComposeResult:  # type: ignore[valid-type]
            yield Static(
                "PROVIDER CUSTOM (nama dan tipe)",
                id="connect-custom-header",
                markup=False,
            )
            yield Static("Nama provider (mis. proxy):", id="connect-custom-label", markup=False)
            yield Input(id="connect-custom-name", placeholder="proxy")
            yield Static(
                "Tipe provider: 1. openai-compatible | 2. anthropic",
                id="connect-custom-type-label",
                markup=False,
            )
            yield Input(
                id="connect-custom-type",
                placeholder="openai-compatible / anthropic",
            )
            yield Static("", id="connect-custom-error", markup=False)
            with Horizontal(id="connect-custom-actions"):
                yield Button("Batal (Esc)", id="connect-custom-cancel")
                yield Button("Lanjut", id="connect-custom-save", variant="primary")

        def on_mount(self) -> None:
            try:
                self.query_one("#connect-custom-name", Input).focus()
            except Exception:
                pass

        def _result(self) -> None:
            try:
                name = str(
                    self.query_one("#connect-custom-name", Input).value or ""
                ).strip()
                raw_type = str(
                    self.query_one("#connect-custom-type", Input).value or ""
                ).strip()
            except Exception:
                name, raw_type = "", ""
            try:
                provider, protocol = onboarding.normalize_custom_provider(
                    name, raw_type
                )
            except Exception as exc:
                self.query_one("#connect-custom-error", Static).update(str(exc))
                return
            self.dismiss({"provider": provider, "protocol": protocol})

        def on_input_submitted(self, event: Any) -> None:
            event.stop()
            self._result()

        def on_button_pressed(self, event: Any) -> None:
            event.stop()
            if str(getattr(event.button, "id", "")) == "connect-custom-save":
                self._result()
            else:
                self.dismiss(None)

        def action_cancel(self) -> None:
            self.dismiss(None)

    class ConnectUrlModal(ModalScreen[Any]):
        """Editable base_url confirmation before any request or key storage."""

        BINDINGS = [Binding("escape", "cancel", "Batal")]

        def __init__(
            self,
            *,
            provider: str,
            auth_name: str,
            base_url: str = "",
            official_url: str | None = None,
            protocol: str = "openai-compatible",
            custom: bool = False,
            warning: str | None = None,
        ) -> None:
            super().__init__()
            self.provider = provider
            self.auth_name = auth_name
            self.base_url = base_url
            self.official_url = official_url
            self.protocol = protocol
            self.custom = bool(custom)
            self.warning = warning or (
                onboarding.url_warning(provider, base_url, official_url)
                if base_url
                else None
            )

        def compose(self) -> ComposeResult:  # type: ignore[valid-type]
            yield Static(
                f"BASE URL {self.provider} (langkah 2/4)",
                id="connect-url-header",
                markup=False,
            )
            yield Static(
                "Base URL (terisi, bisa diedit; konfirmasi sebelum API key):",
                id="connect-url-label",
                markup=False,
            )
            yield Input(
                value=self.base_url,
                id="connect-url-input",
                placeholder="https://...",
            )
            yield Static(
                self.warning or "",
                id="connect-url-warning",
                markup=False,
            )
            yield Static("", id="connect-url-error", markup=False)
            with Horizontal(id="connect-url-actions"):
                yield Button("Batal (Esc)", id="connect-url-cancel")
                yield Button("Konfirmasi URL", id="connect-url-save", variant="primary")

        def on_mount(self) -> None:
            try:
                self.query_one("#connect-url-input", Input).focus()
            except Exception:
                pass

        def _current_url(self) -> str:
            try:
                raw = str(
                    self.query_one("#connect-url-input", Input).value or ""
                ).strip()
            except Exception:
                raw = ""
            return raw or self.base_url

        def _refresh_warning(self) -> str | None:
            value = self._current_url()
            warning = (
                onboarding.url_warning(self.provider, value, self.official_url)
                if value
                else None
            )
            try:
                self.query_one("#connect-url-warning", Static).update(
                    warning or ""
                )
            except Exception:
                pass
            return warning

        def on_input_changed(self, event: Any) -> None:
            self._refresh_warning()

        def _result(self) -> None:
            try:
                raw = str(
                    self.query_one("#connect-url-input", Input).value or ""
                ).strip()
            except Exception:
                raw = ""
            chosen = raw or self.base_url
            error = self.query_one("#connect-url-error", Static)
            if not chosen:
                error.update("base_url wajib diisi.")
                return
            try:
                validated = onboarding.validate_connect_base_url(
                    chosen, "base_url"
                )
            except Exception as exc:
                error.update(str(exc))
                return
            warning = onboarding.url_warning(
                self.provider, validated, self.official_url
            )
            self.dismiss(
                {
                    "provider": self.provider,
                    "auth_name": self.auth_name,
                    "base_url": validated,
                    "protocol": self.protocol,
                    "custom": self.custom,
                    "warning": warning,
                }
            )

        def on_input_submitted(self, event: Any) -> None:
            event.stop()
            self._result()

        def on_button_pressed(self, event: Any) -> None:
            event.stop()
            if str(getattr(event.button, "id", "")) == "connect-url-save":
                self._result()
            else:
                self.dismiss(None)

        def action_cancel(self) -> None:
            self.dismiss(None)

    class ConnectModal(ModalScreen[Any]):
        """Masked API-key entry for ``/connect``; never logs or echoes the key."""

        BINDINGS = [Binding("escape", "cancel", "Batal")]

        def __init__(
            self,
            *,
            provider: str,
            auth_name: str,
            base_url: str = "",
            protocol: str = "",
            existing_usable: bool = False,
        ) -> None:
            super().__init__()
            self.provider = provider
            self.auth_name = auth_name
            self.base_url = base_url
            self.protocol = protocol
            self.existing_usable = bool(existing_usable)

        def compose(self) -> ComposeResult:  # type: ignore[valid-type]
            yield Static(
                f"CONNECT {self.provider} -> auth '{self.auth_name}'",
                id="connect-header",
                markup=False,
            )
            if self.base_url:
                yield Static(
                    f"base_url terkonfirmasi: {self.base_url}",
                    id="connect-base",
                    markup=False,
                )
            label = (
                "API key (input tersamar; kosong = pertahankan key lama):"
                if self.existing_usable
                else "API key (input tersamar, tidak disimpan di transcript):"
            )
            yield Static(label, id="connect-label", markup=False)
            yield Input(
                password=True,
                id="connect-key",
                placeholder="API key...",
            )
            with Horizontal(id="connect-actions"):
                yield Button("Batal (Esc)", id="connect-cancel")
                yield Button("Simpan", id="connect-save", variant="primary")

        def on_mount(self) -> None:
            try:
                self.query_one("#connect-key", Input).focus()
            except Exception:
                pass

        def _result(self) -> None:
            try:
                secret = str(self.query_one("#connect-key", Input).value or "").strip()
            except Exception:
                secret = ""
            self.dismiss(
                {
                    "provider": self.provider,
                    "auth_name": self.auth_name,
                    "api_key": secret,
                    "base_url": self.base_url,
                    "protocol": self.protocol,
                    "keep_existing": bool(
                        not secret and self.existing_usable
                    ),
                }
            )

        def on_input_submitted(self, event: Any) -> None:
            event.stop()
            self._result()

        def on_button_pressed(self, event: Any) -> None:
            event.stop()
            if str(getattr(event.button, "id", "")) == "connect-save":
                self._result()
            else:
                self.dismiss(None)

        def action_cancel(self) -> None:
            self.dismiss(None)

    class ConnectModelModal(ModalScreen[Any]):
        """Model selection (fetched list or manual id) after masked key entry."""

        BINDINGS = [Binding("escape", "cancel", "Batal", priority=True)]

        def __init__(
            self,
            *,
            provider: str,
            auth_name: str,
            models: list[str],
            existing_model: str = "",
        ) -> None:
            super().__init__()
            self.provider = provider
            self.auth_name = auth_name
            self.models = list(models)
            self.existing_model = existing_model

        def compose(self) -> ComposeResult:  # type: ignore[valid-type]
            yield Static(
                f"MODEL {self.provider} (auth '{self.auth_name}')",
                id="connect-model-header",
                markup=False,
            )
            if self.models:
                lines = ["Model tersedia:"]
                for index, model_id in enumerate(self.models[:50], start=1):
                    lines.append(f"  {index}. {model_id}")
                lines.append(
                    f"Masukkan nomor (1-{min(len(self.models), 50)}) atau id "
                    "model manual; Enter memilih default."
                )
            else:
                lines = [
                    "Daftar model tidak tersedia; ketik id model manual "
                    "(Enter kosong = lewati)."
                ]
            yield Static("\n".join(lines), id="connect-model-list", markup=False)
            if self.existing_model:
                yield Static(
                    f"Model saat ini: {self.existing_model}",
                    id="connect-model-existing",
                    markup=False,
                )
            yield Input(
                id="connect-model-input",
                placeholder=self.models[0] if self.models else "provider:model-id",
            )
            with Horizontal(id="connect-model-actions"):
                yield Button("Batal (Esc)", id="connect-model-cancel")
                yield Button("Simpan", id="connect-model-save", variant="primary")

        def on_mount(self) -> None:
            try:
                self.query_one("#connect-model-input", Input).focus()
            except Exception:
                pass

        def _result(self) -> None:
            try:
                raw = str(
                    self.query_one("#connect-model-input", Input).value or ""
                ).strip()
            except Exception:
                raw = ""
            try:
                model_id = onboarding.resolve_model_choice(raw, self.models)
            except Exception:
                model_id = None
            self.dismiss(
                {
                    "provider": self.provider,
                    "auth_name": self.auth_name,
                    "model_id": model_id,
                }
            )

        def on_input_submitted(self, event: Any) -> None:
            event.stop()
            self._result()

        def on_button_pressed(self, event: Any) -> None:
            event.stop()
            if str(getattr(event.button, "id", "")) == "connect-model-save":
                self._result()
            else:
                self.dismiss(None)

        def action_cancel(self) -> None:
            self.dismiss(None)

    class HelpModal(ModalScreen[None]):
        """Keyboard-shortcut help overlay (F1)."""

        BINDINGS = [
            Binding("escape", "close", "Tutup", priority=True),
            Binding("enter", "close", "Tutup", priority=True),
        ]

        def compose(self) -> ComposeResult:  # type: ignore[valid-type]
            with VerticalScroll(id="help-scroll"):
                yield Static(
                    render.render_keymap_help(),
                    id="help-content",
                    markup=False,
                )
            with Horizontal(id="help-actions"):
                yield Button("Tutup (Esc)", id="help-close")

        def action_close(self) -> None:
            self.dismiss(None)

        def on_button_pressed(self, event: Any) -> None:
            event.stop()
            self.dismiss(None)

    class SearchModal(ModalScreen[Any]):
        """Live transcript search modal (Ctrl+F)."""

        BINDINGS = [
            Binding("escape", "cancel", "Tutup", priority=True),
            Binding("enter", "accept", "Lompat", priority=True),
            Binding("up", "prev", show=False, priority=True),
            Binding("down", "next", show=False, priority=True),
        ]

        def __init__(
            self, *,
            state: CockpitState,
            initial_query: str = "",
        ) -> None:
            super().__init__()
            self._state = state
            self._initial_query = str(initial_query or "")
            self._query = self._initial_query
            self._selected = 0
            self._matches: list[search_mod.TranscriptMatch] = (
                search_mod.search_transcript(state, self._query)
            )

        def compose(self) -> ComposeResult:  # type: ignore[valid-type]
            yield Input(
                value=self._initial_query,
                id="search-input",
                placeholder="Cari di transcript...",
            )
            with VerticalScroll(id="search-scroll"):
                yield Static(
                    render.render_search_results(
                        self._query, self._matches, self._selected
                    ),
                    id="search-results",
                    markup=False,
                )
            with Horizontal(id="search-actions"):
                yield Button("Tutup (Esc)", id="search-cancel")

        def on_mount(self) -> None:
            self._refresh()
            try:
                self.query_one("#search-input", Input).focus()
            except Exception:
                pass

        def _refresh(self) -> None:
            self._matches = search_mod.search_transcript(self._state, self._query)
            if self._matches:
                self._selected = max(
                    0, min(self._selected, len(self._matches) - 1)
                )
            else:
                self._selected = 0
            try:
                self.query_one("#search-results", Static).update(
                    render.render_search_results(
                        self._query, self._matches, self._selected
                    )
                )
            except Exception:
                pass

        def on_input_changed(self, event: Any) -> None:
            self._query = str(getattr(event, "value", "") or "")
            self._selected = 0
            self._refresh()

        def on_input_submitted(self, event: Any) -> None:
            event.stop()
            self.action_accept()

        def action_prev(self) -> None:
            if self._matches:
                self._selected = (self._selected - 1) % len(self._matches)
                self._refresh()

        def action_next(self) -> None:
            if self._matches:
                self._selected = (self._selected + 1) % len(self._matches)
                self._refresh()

        def action_accept(self) -> None:
            matches = search_mod.search_transcript(self._state, self._query)
            selected = (
                max(0, min(self._selected, len(matches) - 1))
                if matches
                else 0
            )
            self.dismiss(
                {
                    "query": self._query,
                    "matches": matches,
                    "selected": selected,
                }
            )

        def action_cancel(self) -> None:
            self.dismiss(None)

        def on_button_pressed(self, event: Any) -> None:
            event.stop()
            self.dismiss(None)

    class PickerModal(ModalScreen[Any]):
        """Searchable single-select picker for sessions and models."""

        BINDINGS = [
            Binding("escape", "cancel", "Batal", priority=True),
            Binding("enter", "accept", "Pilih", priority=True),
            Binding("up", "prev", show=False, priority=True),
            Binding("down", "next", show=False, priority=True),
        ]

        def __init__(
            self,
            *,
            title: str,
            items: list[dict[str, Any]],
            initial_query: str = "",
        ) -> None:
            super().__init__()
            self._title = str(title or "PILIH")
            self._items = list(items)
            self._query = str(initial_query or "")
            self._selected = 0
            self._filtered = self._filter(self._query)

        def _filter(self, query: str) -> list[dict[str, Any]]:
            needle = str(query or "").strip().casefold()
            if not needle:
                return list(self._items)
            return [
                item
                for item in self._items
                if needle
                in (
                    str(item.get("label") or "")
                    + " "
                    + str(item.get("detail") or "")
                ).casefold()
            ]

        def compose(self) -> ComposeResult:  # type: ignore[valid-type]
            yield Input(
                value=self._query,
                id="picker-input",
                placeholder="Filter...",
            )
            with VerticalScroll(id="picker-scroll"):
                yield Static(
                    render.render_picker(
                        self._title,
                        self._filtered,
                        self._selected,
                        self._query,
                    ),
                    id="picker-results",
                    markup=False,
                )
            with Horizontal(id="picker-actions"):
                yield Button("Batal (Esc)", id="picker-cancel")

        def on_mount(self) -> None:
            self._refresh()
            try:
                self.query_one("#picker-input", Input).focus()
            except Exception:
                pass

        def _refresh(self) -> None:
            self._filtered = self._filter(self._query)
            if self._filtered:
                self._selected = max(
                    0, min(self._selected, len(self._filtered) - 1)
                )
            else:
                self._selected = 0
            try:
                self.query_one("#picker-results", Static).update(
                    render.render_picker(
                        self._title,
                        self._filtered,
                        self._selected,
                        self._query,
                    )
                )
            except Exception:
                pass

        def on_input_changed(self, event: Any) -> None:
            self._query = str(getattr(event, "value", "") or "")
            self._selected = 0
            self._refresh()

        def on_input_submitted(self, event: Any) -> None:
            event.stop()
            self.action_accept()

        def action_prev(self) -> None:
            if self._filtered:
                self._selected = (self._selected - 1) % len(self._filtered)
                self._refresh()

        def action_next(self) -> None:
            if self._filtered:
                self._selected = (self._selected + 1) % len(self._filtered)
                self._refresh()

        def action_accept(self) -> None:
            if not self._filtered:
                self.dismiss(None)
                return
            index = max(0, min(self._selected, len(self._filtered) - 1))
            item = self._filtered[index]
            self.dismiss(item.get("value", item.get("label")))

        def action_cancel(self) -> None:
            self.dismiss(None)

        def on_button_pressed(self, event: Any) -> None:
            event.stop()
            self.dismiss(None)

        def _item_line_map(self) -> dict[int, int]:
            total = len(self._filtered)
            if not total:
                return {}
            bounded = max(0, min(self._selected, total - 1))
            max_items = 10
            start = 0
            end = total
            if total > max_items:
                start = max(0, min(bounded - (max_items // 2), total - max_items))
                end = start + max_items
            line = 1
            if start > 0:
                line += 1
            mapping: dict[int, int] = {}
            for index in range(start, end):
                mapping[line] = index
                line += 1
            return mapping

        def on_click(self, event: Any) -> None:
            try:
                results = self.query_one("#picker-results", Static)
                scroll = self.query_one("#picker-scroll", VerticalScroll)
                line = int(
                    int(event.screen_y)
                    - int(results.region.y)
                    + int(float(getattr(scroll, "scroll_y", 0) or 0))
                )
            except Exception:
                return
            index = self._item_line_map().get(line)
            if index is None:
                return
            self._selected = index
            event.stop()
            self.action_accept()

    class PreferencesModal(ModalScreen[Any]):
        """TUI preferences editor bound to the active single config source."""

        BINDINGS = [Binding("escape", "cancel", "Batal", priority=True)]

        def __init__(
            self,
            *,
            theme: str,
            source_label: str,
            config_path: str,
            workspace: str = "",
        ) -> None:
            super().__init__()
            self.theme = render.normalize_theme_name(theme)
            self._source_label = source_label
            self._config_path = config_path
            self._workspace = workspace

        def compose(self) -> ComposeResult:  # type: ignore[valid-type]
            yield Static(
                render.render_preferences_summary(
                    theme=self.theme,
                    source_label=self._source_label,
                    config_path=self._config_path,
                    workspace=self._workspace,
                ),
                id="prefs-summary",
                markup=False,
            )
            yield Static("", id="prefs-theme-info", markup=False)
            with Horizontal(id="prefs-actions"):
                yield Button("Ganti tema", id="prefs-theme-toggle")
                yield Button("Batal (Esc)", id="prefs-cancel")
                yield Button("Simpan", id="prefs-save", variant="primary")

        def on_mount(self) -> None:
            self._refresh()

        def _refresh(self) -> None:
            try:
                self.query_one("#prefs-theme-info", Static).update(
                    f"Tema dipilih: {self.theme} (tekan Ganti tema untuk "
                    "beralih gelap/terang)"
                )
            except Exception:
                pass

        def on_button_pressed(self, event: Any) -> None:
            event.stop()
            button_id = str(getattr(event.button, "id", "") or "")
            if button_id == "prefs-theme-toggle":
                self.theme = "light" if self.theme == "dark" else "dark"
                self._refresh()
            elif button_id == "prefs-save":
                self.dismiss({"theme": self.theme, "save": True})
            else:
                self.dismiss(None)

        def action_cancel(self) -> None:
            self.dismiss(None)

    class PlanCard(Container):
        """Inline plan action bar with default-disabled buttons when stale."""

        def __init__(
            self,
            *,
            plan_id: str,
            version: int,
            status: str,
            enabled: bool = True,
        ) -> None:
            super().__init__(id="plan-card")
            self.plan_id = plan_id
            self.version = int(version)
            self.status = status
            self.enabled = bool(enabled)

        def compose(self) -> ComposeResult:  # type: ignore[valid-type]
            yield Static(
                render.render_plan_action_status(
                    self.plan_id,
                    self.version,
                    self.status,
                    enabled=self.enabled,
                ),
                id="plan-status",
                markup=False,
            )
            with Horizontal(id="plan-buttons"):
                yield Button(
                    "Approve (/build)",
                    id="plan-approve",
                    variant="primary",
                    disabled=not self.enabled,
                )
                yield Button(
                    "Revisi (/revise)",
                    id="plan-revise",
                    variant="default",
                    disabled=not self.enabled,
                )
                yield Button(
                    "Batal (/cancel)",
                    id="plan-cancel",
                    variant="error",
                    disabled=not self.enabled,
                )

        def set_plan_state(
            self,
            *,
            plan_id: str,
            version: int,
            status: str,
            enabled: bool,
        ) -> None:
            self.plan_id = plan_id
            self.version = int(version)
            self.status = status
            self.enabled = bool(enabled)
            try:
                self.query_one("#plan-status", Static).update(
                    render.render_plan_action_status(
                        plan_id, version, status, enabled=enabled
                    )
                )
                self.query_one("#plan-approve", Button).disabled = not enabled
                self.query_one("#plan-revise", Button).disabled = not enabled
                self.query_one("#plan-cancel", Button).disabled = not enabled
            except Exception:
                pass

    class CommandOverlayModal(ModalScreen[None]):
        """Centered overlay sheet for local slash command output (/context, /usage)."""

        BINDINGS = [
            Binding("escape", "dismiss_overlay", "Tutup", priority=True),
            Binding("q", "dismiss_overlay", "Tutup", priority=True),
        ]

        def __init__(self, title: str, tag: str, body: Text) -> None:
            super().__init__()
            self._title = str(title or "")
            self._tag = str(tag or "")
            self._body = body

        def compose(self) -> ComposeResult:  # type: ignore[valid-type]
            head = Text()
            head.append("Δ ", style=f"bold {render.ACCENT}")
            head.append(self._title, style=f"bold {render.TEXT}")
            head.append(f"  {self._tag}", style=render.DIM)
            foot = Text()
            foot.append("esc", style=f"bold {render.ACCENT}")
            foot.append(" / ", style=render.DIM)
            foot.append("q", style=f"bold {render.ACCENT}")
            foot.append("  ·  klik × / di luar panel untuk tutup", style=render.DIM)
            with Container(id="overlay-sheet"):
                with Horizontal(id="overlay-header-row"):
                    yield Static(head, id="overlay-header", markup=False)
                    yield Button("× Tutup", id="overlay-close", classes="overlay-close")
                with VerticalScroll(id="overlay-body-scroll"):
                    yield Static(self._body, id="overlay-body", markup=False)
                yield Static(foot, id="overlay-footer", markup=False)

        def action_dismiss_overlay(self) -> None:
            self.dismiss(None)

        def action_cancel(self) -> None:
            self.dismiss(None)

        def action_close(self) -> None:
            self.dismiss(None)

        def on_button_pressed(self, event: Any) -> None:
            event.stop()
            button_id = str(getattr(event.button, "id", "") or "")
            if button_id == "overlay-close":
                self.dismiss(None)

        def on_click(self, event: Any) -> None:
            try:
                sheet = self.query_one("#overlay-sheet")
                region = sheet.region
                inside = (
                    int(region.x) <= int(event.screen_x) < int(region.x + region.width)
                    and int(region.y) <= int(event.screen_y) < int(region.y + region.height)
                )
            except Exception:
                inside = True
            if not inside:
                event.stop()
                self.dismiss(None)

    class ModeSwitcherModal(ModalScreen[Any]):
        """Clickable lane/mode switcher opened from the top-bar badge."""

        BINDINGS = [Binding("escape", "cancel", "Tutup", priority=True)]

        def compose(self) -> ComposeResult:  # type: ignore[valid-type]
            yield Static(
                Text.assemble(
                    ("MODE & LANE", f"bold {render.ACCENT}"),
                    ("  ·  pilih dengan klik atau Esc", render.DIM),
                ),
                id="mode-header",
                markup=False,
            )
            yield Static(
                Text("Ganti lane Executor/Planner atau mode eksekusi aktif.", style=render.MUTED),
                id="mode-hint",
                markup=False,
            )
            with Container(id="mode-modal-body"):
                yield Button("Lane Executor (EXEC)", id="mode-executor", variant="default")
                yield Button("Lane Planner (PLAN)", id="mode-planner", variant="default")
                yield Button("Mode coding", id="mode-coding", variant="default")
                yield Button("Mode multi-agent", id="mode-multiagent", variant="default")
                yield Button("Mode workflow (fail-closed)", id="mode-workflow", variant="default")
                yield Button("Tutup (Esc)", id="mode-cancel", variant="error")

        def on_button_pressed(self, event: Any) -> None:
            event.stop()
            mapping = {
                "mode-executor": "/executor",
                "mode-planner": "/planner",
                "mode-coding": "/mode coding",
                "mode-multiagent": "/mode multi-agent",
                "mode-workflow": "/mode workflow",
            }
            button_id = str(getattr(event.button, "id", "") or "")
            self.dismiss(mapping.get(button_id))

        def action_cancel(self) -> None:
            self.dismiss(None)

    class NewSessionModal(ModalScreen[Any]):
        """Session reset/picker dialog for ``/new``."""

        BINDINGS = [Binding("escape", "cancel", "Batal", priority=True)]

        def compose(self) -> ComposeResult:  # type: ignore[valid-type]
            yield Static(
                Text.assemble(
                    ("SESI BARU", f"bold {render.ACCENT}"),
                    ("  ·  /new", render.DIM),
                ),
                id="new-session-header",
                markup=False,
            )
            yield Static(
                Text(
                    "Mulai sesi baru dengan checkpoint Turn-1, atau pilih sesi yang sudah ada.",
                    style=render.MUTED,
                ),
                id="new-session-hint",
                markup=False,
            )
            with Container(id="new-session-modal-body"):
                yield Button("Mulai sesi baru (/new)", id="session-new-confirm", variant="primary")
                yield Button("Pilih sesi...", id="session-new-pick", variant="default")
                yield Button("Batal (Esc)", id="session-new-cancel", variant="error")

        def on_button_pressed(self, event: Any) -> None:
            event.stop()
            button_id = str(getattr(event.button, "id", "") or "")
            if button_id == "session-new-confirm":
                self.dismiss("new")
            elif button_id == "session-new-pick":
                self.dismiss("pick")
            else:
                self.dismiss(None)

        def action_cancel(self) -> None:
            self.dismiss(None)

    class CockpitApp(App[None]):
        """Delta Cockpit TUI (Tahap B)."""

        MAX_STREAM_BUFFER_CHARS = 20_000
        MAX_EVENTS_PER_PUMP = 200
        SPINNER_FRAMES = "|/-\\"

        CSS = """
        Screen {
            layers: base overlay;
            layout: vertical;
            background: #111216;
            color: #eceef2;
        }
        #top-bar {
            height: 2;
            width: 100%;
            padding: 0 2;
            background: #111216;
            color: #8c92a4;
            border-bottom: solid #20232c;
            layout: horizontal;
            align: left middle;
            overflow-x: hidden;
        }
        #top-bar .pill {
            height: 1;
            width: auto;
            padding: 0;
            background: #111216;
            color: #8c92a4;
        }
        #top-bar .pill:hover {
            background: #2b201d;
            color: #eceef2;
        }
        #top-bar .pill-sep {
            height: 1;
            width: auto;
            padding: 0;
            background: #111216;
            color: #5c6273;
        }
        #top-lane-pill {
            text-style: bold;
        }
        #top-gateway-pill {
            color: #6ec89b;
        }
        #workspace {
            height: 1fr;
            width: 100%;
            background: #111216;
        }
        #rail-pane {
            display: none;
            width: 18;
            height: 100%;
            padding: 1 1 0 1;
            background: #111216;
            color: #eceef2;
            border-right: solid #20232c;
            overflow-y: auto;
        }
        #transcript-box {
            width: 1fr;
            height: 100%;
            layout: vertical;
            background: #111216;
        }
        #hero {
            height: auto;
            padding: 2 2 1 2;
            margin: 1 2 1 2;
            background: #17191f;
            border: round #262a35;
        }
        #hero:hover {
            border: round #d97757;
        }
        #hero.hidden {
            display: none;
        }
        #transcript-pane {
            height: 1fr;
            padding: 0 2;
            background: #111216;
            color: #eceef2;
            scrollbar-size-vertical: 1;
        }
        #stream-live {
            height: auto;
            max-height: 5;
            padding: 0 2;
            background: #111216;
            color: #eceef2;
        }
        #transcript-footer {
            height: 1;
            padding: 0 2;
            background: #111216;
            color: #5c6273;
            layout: horizontal;
            overflow-x: hidden;
        }
        #transcript-footer .footer-status {
            height: 1;
            width: auto;
            background: #111216;
            color: #5c6273;
        }
        #transcript-footer .hint-chip {
            height: 1;
            width: auto;
            padding: 0;
            background: #111216;
            color: #8c92a4;
        }
        #transcript-footer .hint-chip:hover {
            background: #2b201d;
            color: #eceef2;
        }
        #transcript-footer .hint-static {
            height: 1;
            width: auto;
            background: #111216;
            color: #5c6273;
        }
        Screen.palette-open #transcript-footer {
            visibility: hidden;
        }
        #inspector-pane {
            width: 28;
            height: 100%;
            padding: 1 1 0 1;
            background: #14161c;
            color: #eceef2;
            border-left: solid #20232c;
            overflow-y: auto;
            scrollbar-size-vertical: 1;
        }
        #inspector-header {
            height: 1;
            width: 100%;
            background: #14161c;
            color: #eceef2;
        }
        #inspector-tabs {
            height: 1;
            max-height: 1;
            width: 100%;
            background: #14161c;
            layout: horizontal;
            overflow-x: auto;
            overflow-y: hidden;
            scrollbar-size-horizontal: 0;
        }
        .inspector-tab {
            height: 1;
            width: auto;
            padding: 0 1;
            background: #14161c;
            color: #8c92a4;
        }
        .inspector-tab:hover {
            background: #2b201d;
            color: #eceef2;
        }
        .inspector-tab.active {
            background: #2b201d;
            color: #d97757;
            text-style: bold;
        }
        #inspector-content {
            height: auto;
            width: 100%;
            background: #14161c;
            color: #eceef2;
        }
        #rail-strip {
            display: none;
            height: 1;
            width: 100%;
            padding: 0 2;
            background: #17191f;
            color: #eceef2;
        }
        #palette {
            display: none;
            layer: overlay;
            dock: bottom;
            offset: 0 -7;
            width: 74;
            max-width: 96%;
            height: auto;
            max-height: 13;
            margin: 0 4;
            padding: 0 1;
            background: #1a1d26;
            border: round #d97757;
            color: #eceef2;
            layout: vertical;
        }
        #palette.palette-open {
            display: block;
        }
        #palette-header {
            height: 1;
            width: 100%;
            background: #1a1d26;
            color: #8c92a4;
        }
        #palette-prev,
        #palette-more {
            height: 1;
            width: 100%;
            background: #1a1d26;
            color: #5c6273;
        }
        .palette-row {
            height: 1;
            width: 100%;
            background: #1a1d26;
            color: #8c92a4;
        }
        .palette-row:hover {
            background: #2b201d;
            color: #eceef2;
        }
        .palette-row.selected {
            background: #2b201d;
        }
        #composer-wrap {
            height: auto;
            width: 1fr;
            margin: 0 2;
            padding: 0;
            background: #17191f;
            border: round #2c313f;
            layout: vertical;
        }
        #composer-wrap:focus-within {
            border: round #d97757;
        }
        #composer-row {
            height: 3;
            width: 100%;
            align: left middle;
            padding: 0 1;
            background: #17191f;
        }
        #composer-prompt {
            width: 3;
            background: #17191f;
            color: #d97757;
        }
        #composer {
            width: 1fr;
            height: 1;
            border: none;
            padding: 0;
            background: #17191f;
            color: #eceef2;
        }
        #composer:focus {
            border: none;
        }
        #composer .text-area--cursor-line {
            background: #17191f;
        }
        #composer .text-area--placeholder {
            color: #5c6273;
        }
        #composer-mascot {
            width: auto;
            padding: 0 1;
            background: #17191f;
        }
        #composer-mascot:hover {
            background: #2b201d;
        }
        #composer-hint {
            height: 1;
            padding: 0 2;
            color: #5c6273;
            background: #17191f;
            layout: horizontal;
            overflow-x: hidden;
        }
        #composer-hint .hint-static {
            height: 1;
            width: auto;
            background: #17191f;
            color: #5c6273;
        }
        #composer-hint .hint-chip {
            height: 1;
            width: auto;
            padding: 0;
            background: #17191f;
            color: #8c92a4;
        }
        #composer-hint .hint-chip:hover {
            background: #2b201d;
            color: #eceef2;
        }
        #status-bar {
            height: 1;
            width: 100%;
            padding: 0 2;
            background: #111216;
            color: #8c92a4;
            layout: horizontal;
            overflow-x: hidden;
        }
        #status-bar .pill {
            height: 1;
            width: auto;
            padding: 0;
            background: #111216;
            color: #8c92a4;
        }
        #status-bar .pill:hover {
            background: #2b201d;
            color: #eceef2;
        }
        #status-bar .pill-sep {
            height: 1;
            width: auto;
            background: #111216;
            color: #5c6273;
        }
        Screen.compact #rail-pane,
        Screen.minimal #rail-pane {
            display: none;
        }
        Screen.compact #rail-strip,
        Screen.minimal #rail-strip {
            display: none;
        }
        Screen.compact #inspector-pane,
        Screen.minimal #inspector-pane {
            display: none;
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
        #plan-card-slot {
            display: none;
            height: auto;
            padding: 0 2;
            background: #111216;
        }
        #plan-card-slot.has-plan {
            display: block;
        }
        #command-panel-slot {
            display: none;
            height: auto;
            max-height: 12;
            padding: 0 2;
            background: #17191f;
            color: #eceef2;
            border-top: solid #262a35;
            overflow-y: auto;
        }
        #command-panel-slot.has-panel {
            display: block;
        }
        #command-panel {
            height: auto;
            width: 100%;
            background: #17191f;
            color: #eceef2;
        }
        #notice-line {
            display: none;
            height: 1;
            width: 100%;
            padding: 0 2;
            background: #17191f;
            color: #eceef2;
        }
        #notice-line.has-notice {
            display: block;
        }
        #plan-card {
            height: auto;
            width: 100%;
            layout: vertical;
            background: #111216;
        }
        #plan-status {
            height: 1;
            background: #111216;
            color: #eceef2;
        }
        #plan-buttons {
            height: auto;
            layout: horizontal;
            background: #111216;
        }
        #plan-buttons Button {
            height: 3;
            min-width: 0;
            width: auto;
            margin: 0 1 0 0;
        }
        ConfirmationModal {
            align: center middle;
            background: #090a0d 72%;
        }
        #confirm-modal {
            width: 88;
            max-width: 92%;
            height: auto;
            max-height: 90%;
            background: #17191f;
            border: solid #e06c75;
            padding: 1 2;
            layout: vertical;
        }
        #confirm-header {
            height: auto;
            width: 100%;
        }
        #confirm-scroll {
            height: auto;
            max-height: 10;
            border: solid #262a35;
            background: #111216;
            padding: 0 1;
            margin: 1 0;
            overflow-y: auto;
            scrollbar-size-vertical: 1;
        }
        #confirm-detail {
            height: auto;
            width: 100%;
        }
        #confirm-meta {
            height: auto;
            width: 100%;
            margin-bottom: 1;
        }
        #confirm-actions {
            height: auto;
            width: 100%;
            layout: horizontal;
            align-horizontal: right;
        }
        #connect-actions Button, #connect-model-actions Button {
            margin-left: 1;
        }
        ConnectModal, ConnectModelModal, ConnectProviderModal, ConnectCustomModal, ConnectUrlModal {
            align: center middle;
            background: #090a0d 72%;
        }
        #connect-model-actions {
            height: auto;
            width: 100%;
            layout: horizontal;
            align-horizontal: right;
        }
        #connect-header {
            height: 1;
            text-style: bold;
        }
        #connect-base, #connect-label {
            height: auto;
            margin-top: 1;
        }
        #connect-key {
            margin-top: 1;
        }
        HelpModal, SearchModal, PickerModal, PreferencesModal, CommandOverlayModal {
            align: center middle;
        }
        HelpModal, SearchModal, PickerModal, PreferencesModal {
            background: #090a0d 72%;
        }
        #help-modal, #search-modal, #picker-modal, #prefs-modal {
            width: 82;
            max-width: 92%;
            height: auto;
            max-height: 88%;
            background: #17191f;
            border: solid #d97757;
            padding: 1 2;
            layout: vertical;
        }
        #help-scroll, #search-scroll, #picker-scroll {
            height: auto;
            max-height: 20;
            border: solid #262a35;
            background: #111216;
            padding: 0 1;
            margin: 1 0;
            overflow-y: auto;
            scrollbar-size-vertical: 1;
        }
        #help-content, #search-results, #picker-results {
            height: auto;
            width: 100%;
        }
        #search-input, #picker-input {
            margin-top: 1;
            background: #1d2028;
            color: #eceef2;
        }
        #help-actions, #search-actions, #picker-actions, #prefs-actions {
            height: auto;
            width: 100%;
            layout: horizontal;
            align-horizontal: right;
        }
        #prefs-theme-info {
            height: auto;
            width: 100%;
            margin: 1 0;
        }
        CommandOverlayModal {
            align: center middle;
            background: #090a0d 72%;
        }
        ModeSwitcherModal, NewSessionModal {
            align: center middle;
            background: #090a0d 72%;
        }
        #overlay-sheet {
            width: 72;
            max-width: 90%;
            height: auto;
            max-height: 82%;
            background: #17191f;
            border: round #d97757;
            padding: 1 2;
            layout: vertical;
        }
        #overlay-header-row {
            height: auto;
            width: 100%;
            layout: horizontal;
            align: left middle;
            border-bottom: solid #262a35;
            margin-bottom: 1;
        }
        #overlay-header {
            height: auto;
            width: 1fr;
            color: #eceef2;
        }
        .overlay-close {
            height: 1;
            min-width: 0;
            width: auto;
            padding: 0 1;
            border: none;
            background: transparent;
            color: #d97757;
            text-style: bold;
        }
        .overlay-close:hover {
            background: #2b201d;
            color: #eceef2;
        }
        #mode-header, #new-session-header {
            height: auto;
            width: 100%;
            padding: 0 1;
            margin-bottom: 1;
        }
        #mode-hint, #new-session-hint {
            height: auto;
            width: 100%;
            padding: 0 1;
            margin-bottom: 1;
        }
        #mode-modal-body, #new-session-modal-body {
            width: 62;
            max-width: 90%;
            height: auto;
            background: #17191f;
            border: round #d97757;
            padding: 1 2;
            layout: vertical;
        }
        #mode-modal-body Button, #new-session-modal-body Button {
            height: 1;
            min-width: 0;
            width: 100%;
            margin: 0 0 1 0;
            padding: 0 1;
            border: none;
            background: #1d2028;
            color: #eceef2;
        }
        #mode-modal-body Button:hover, #new-session-modal-body Button:hover {
            background: #2b201d;
            color: #d97757;
        }
        #overlay-body-scroll {
            height: auto;
            max-height: 30;
            scrollbar-size-vertical: 1;
        }
        #overlay-body {
            height: auto;
            color: #eceef2;
        }
        #overlay-footer {
            height: 1;
            margin-top: 1;
            color: #5c6273;
        }
        Screen.theme-light {
            background: #f7f5f2;
            color: #1b1d22;
        }
        Screen.theme-light #top-bar {
            background: #f7f5f2;
            color: #1b1d22;
            border-bottom: solid #ded8cf;
        }
        Screen.theme-light #workspace,
        Screen.theme-light #transcript-box,
        Screen.theme-light #transcript-pane,
        Screen.theme-light #stream-live,
        Screen.theme-light #transcript-footer,
        Screen.theme-light #rail-pane,
        Screen.theme-light #status-bar,
        Screen.theme-light #plan-card-slot,
        Screen.theme-light #plan-card,
        Screen.theme-light #plan-status,
        Screen.theme-light #plan-buttons,
        Screen.theme-light #command-panel-slot,
        Screen.theme-light #command-panel,
        Screen.theme-light #notice-line {
            background: #f7f5f2;
            color: #1b1d22;
        }
        Screen.theme-light #hero,
        Screen.theme-light #composer-wrap,
        Screen.theme-light #composer-row,
        Screen.theme-light #composer-prompt,
        Screen.theme-light #composer-mascot,
        Screen.theme-light #composer-hint,
        Screen.theme-light #inspector-pane,
        Screen.theme-light #inspector-content,
        Screen.theme-light #rail-strip,
        Screen.theme-light #palette {
            background: #ffffff;
            color: #1b1d22;
        }
        Screen.theme-light #hero {
            border: round #d8d2c8;
        }
        Screen.theme-light #transcript-footer,
        Screen.theme-light #composer-hint {
            color: #646a78;
        }
        Screen.theme-light #rail-pane {
            border-right: solid #e4ded5;
        }
        Screen.theme-light #inspector-pane {
            border-left: solid #ded8cf;
        }
        Screen.theme-light #composer-wrap {
            background: #ffffff;
            border: round #d5cfc7;
        }
        Screen.theme-light #composer-wrap:focus-within {
            border: round #c25a3a;
        }
        Screen.theme-light #composer {
            background: #ffffff;
            color: #1b1d22;
        }
        Screen.theme-light #composer .text-area--cursor-line {
            background: #ffffff;
        }
        Screen.theme-light #composer .text-area--placeholder {
            color: #646a78;
        }
        Screen.theme-light #palette {
            border: round #c25a3a;
        }
        Screen.theme-light #help-modal,
        Screen.theme-light #search-modal,
        Screen.theme-light #picker-modal,
        Screen.theme-light #prefs-modal,
        Screen.theme-light #confirm-modal,
        Screen.theme-light #overlay-sheet,
        Screen.theme-light #mode-modal-body,
        Screen.theme-light #new-session-modal-body,
        Screen.theme-light ConnectModal,
        Screen.theme-light ConnectModelModal,
        Screen.theme-light ConnectProviderModal,
        Screen.theme-light ConnectCustomModal,
        Screen.theme-light ConnectUrlModal {
            background: #ffffff;
            color: #1b1d22;
        }
        Screen.theme-light #top-bar .pill,
        Screen.theme-light #top-bar .pill-sep,
        Screen.theme-light #status-bar .pill,
        Screen.theme-light #status-bar .pill-sep,
        Screen.theme-light #composer-hint .hint-chip,
        Screen.theme-light #composer-hint .hint-static,
        Screen.theme-light #transcript-footer .hint-chip,
        Screen.theme-light #transcript-footer .hint-static,
        Screen.theme-light #transcript-footer .footer-status,
        Screen.theme-light #palette,
        Screen.theme-light #palette-header,
        Screen.theme-light #palette-prev,
        Screen.theme-light #palette-more,
        Screen.theme-light .palette-row,
        Screen.theme-light #inspector-header,
        Screen.theme-light #inspector-tabs,
        Screen.theme-light .inspector-tab {
            background: #ffffff;
            color: #1b1d22;
        }
        Screen.theme-light #top-bar .pill:hover,
        Screen.theme-light #status-bar .pill:hover,
        Screen.theme-light #composer-hint .hint-chip:hover,
        Screen.theme-light #transcript-footer .hint-chip:hover,
        Screen.theme-light .palette-row:hover,
        Screen.theme-light .palette-row.selected,
        Screen.theme-light .inspector-tab:hover,
        Screen.theme-light .inspector-tab.active {
            background: #f6e4dc;
            color: #c25a3a;
        }
        Screen.theme-light #mode-modal-body Button,
        Screen.theme-light #new-session-modal-body Button {
            background: #f0ece7;
            color: #1b1d22;
        }
        Screen.theme-light #overlay-sheet {
            border: round #c25a3a;
        }
        Screen.theme-light #overlay-header,
        Screen.theme-light #overlay-body,
        Screen.theme-light #overlay-footer {
            color: #1b1d22;
        }
        Screen.theme-light #overlay-header {
            border-bottom: solid #d8d2c8;
        }
        Screen.theme-light #help-scroll,
        Screen.theme-light #search-scroll,
        Screen.theme-light #picker-scroll,
        Screen.theme-light #confirm-scroll {
            background: #f7f5f2;
            border: solid #d8d2c8;
            color: #1b1d22;
        }
        Screen.theme-light #search-input,
        Screen.theme-light #picker-input {
            background: #ffffff;
            color: #1b1d22;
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
            Binding("ctrl+5", "tab_plan", "Plan", priority=True, show=False),
            Binding("ctrl+6", "tab_learn", "Learn", priority=True, show=False),
            Binding("ctrl+7", "tab_check", "Check", priority=True, show=False),
            Binding("ctrl+8", "tab_agent", "Agent", priority=True, show=False),
            Binding("ctrl+r", "refresh_inspector", "Refresh", priority=True, show=False),
            Binding("pageup", "inspector_page_up", "Inspector atas", priority=True, show=False),
            Binding("pagedown", "inspector_page_down", "Inspector bawah", priority=True, show=False),
            Binding("ctrl+t", "toggle_theme", "Tema", priority=True, show=False),
            Binding("ctrl+f", "open_search", "Cari", priority=True, show=False),
            Binding("f3", "search_next", "Hasil berikutnya", priority=True, show=False),
            Binding("shift+f3", "search_prev", "Hasil sebelumnya", priority=True, show=False),
            Binding("f1", "open_help", "Bantuan", priority=True, show=False),
            Binding("ctrl+s", "open_sessions", "Sesi", priority=True, show=False),
            Binding("ctrl+m", "open_models", "Model", priority=True, show=False),
            Binding("ctrl+comma", "open_preferences", "Preferensi", priority=True, show=False),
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
            theme: str | None = None,
            mode: str | None = None,
        ) -> None:
            super().__init__()
            self._config_path = Path(config_path).resolve()
            self._workspace = workspace
            self._model_override = model_override
            self._session_id = session_id
            self._client = client
            self._ledger_path = ledger_path
            self._usage_db_path = usage_db_path
            self._mode = mode
            self._config_source = "explicit"
            self._config_source_label = "explicit"
            self._config_workspace = str(
                Path(workspace).resolve() if workspace is not None else self._config_path.parent
            )
            preference_theme = "dark"
            try:
                resolved = resolve_config(self._config_path)
                resolved_path = resolved.path.resolve()
                if resolved_path == PACKAGE_DEFAULT_CONFIG.resolve():
                    self._config_source = "package"
                    self._config_source_label = "package-default"
                elif (
                    resolved_path.parent == harness_home().resolve()
                    and resolved_path.name in ("config.json", "config.jsonc")
                ):
                    self._config_source = "global"
                    self._config_source_label = resolved.source_label
                elif resolved_path.name in HARNESS_CONFIG_FILENAMES:
                    self._config_source = "project"
                    self._config_source_label = "project"
                else:
                    self._config_source = "explicit"
                    self._config_source_label = "explicit"
                self._config_workspace = str(resolved.workspace)
                preference_theme = str(
                    tui_preferences(resolved.data).get("theme") or "dark"
                )
            except Exception:
                try:
                    cfg = load_config(self._config_path)
                    preference_theme = str(
                        tui_preferences(cfg).get("theme") or "dark"
                    )
                except Exception:
                    preference_theme = "dark"
            chosen_theme = (
                render.normalize_theme_name(theme)
                if theme is not None
                else render.normalize_theme_name(preference_theme)
            )
            self.theme_name = render.set_theme(chosen_theme)
            self._search_matches: list[Any] = []
            self.adapter = tui_adapter.EventAdapter()
            self.state = CockpitState()
            state_workspace = Path(self._config_workspace)
            state_config: dict[str, Any] | None = None
            state_patterns_file: str | None = None
            try:
                resolved_state = resolve_config(self._config_path)
                state_config = dict(resolved_state.data)
                state_workspace = Path(resolved_state.workspace)
                vault_cfg = (
                    state_config.get("vault", {})
                    if isinstance(state_config.get("vault"), dict)
                    else {}
                )
                raw_patterns = (
                    vault_cfg.get("custom_patterns_file")
                    if isinstance(vault_cfg, dict)
                    else None
                )
                if raw_patterns:
                    pattern_path = Path(str(raw_patterns))
                    if not pattern_path.is_absolute():
                        pattern_path = state_workspace / pattern_path
                    state_patterns_file = str(pattern_path)
            except Exception:
                try:
                    loaded = load_config(self._config_path)
                    state_config = dict(loaded)
                except Exception:
                    state_config = None
            self._state_vault = LocalTokenVault(
                repo_root=state_workspace,
                include_repo_git_shas=False,
                include_lockfile_hashes=False,
                custom_patterns_file=state_patterns_file,
            )
            if state_config is not None:
                try:
                    register_config_secrets(state_config, self._state_vault)
                except Exception:
                    pass
            self.worker: _SessionWorker | None = None
            self._processed_events: list[ev.UIEvent] = []
            self._streamed_text: str = ""
            self._stream_buffer: str = ""
            self._pump_timer: Any = None
            self._tick_timer: Any = None
            self._mascot_timer: Any = None
            self._unmounting = False
            self._widget_ready = False
            self._replaying = False
            self.last_error: str | None = None

            self._confirm_lock = threading.Lock()
            self._confirm_seq = 0
            self._pending_confirmations: dict[int, _PendingConfirmation] = {}
            self._active_modal: Any | None = None
            self._modal_ready_seq = 0
            self._modal_modal_ready = False
            self._modal_pending_request: ConfirmationRequest | None = None
            self._modal_dismiss_guard = False
            self._ui_shutdown = False

            self.layout_tier = "wide"
            self._layout_width = 120
            self._tier: str | None = None
            self._inspector_tab = "Kapsul"
            self._inspector_wide_open = False
            self._inspector_overlay_open = False
            self.mascot_state = "idle"
            self.mascot_tick = 0
            self._mascot_wink_until = 0.0
            self.mascot_click_count = 0
            self.last_chip_detail: ChipDetail | None = None

            self._shown_vault_markers: set[str] = set()
            self._pending_tool_calls: dict[str, ev.ToolCallEvent] = {}
            self._pending_tool_order: list[str] = []
            self._shown_receipts: set[str] = set()
            self._spinner_index = 0
            self._busy_started_at: float | None = None
            self._shown_plan_signature: tuple[str, int, str] | None = None
            self._plan_action_mode = False
            self._notice_seq_seen = 0
            self._notice_expires_at = 0.0

            self.palette_visible = False
            self.palette_items: list[PaletteCommand] = []
            self.palette_index = 0
            self.palette_query = ""
            self._palette_forced = False
            self._palette_suppressed_text: str | None = None

        # --- lifecycle ----------------------------------------------------
        def compose(self) -> ComposeResult:  # type: ignore[valid-type]
            yield TopBar(id="top-bar")
            with Horizontal(id="workspace"):
                yield Static("", id="rail-pane", markup=False)
                with Container(id="transcript-box"):
                    yield HeroPanel("", id="hero", markup=False)
                    yield TranscriptPane(
                        id="transcript-pane",
                        max_lines=4000,
                        min_width=1,
                        wrap=True,
                        auto_scroll=True,
                        markup=False,
                        highlight=False,
                    )
                    yield Static("", id="stream-live", markup=False)
                    yield Container(id="plan-card-slot")
                    with VerticalScroll(id="command-panel-slot"):
                        yield Static("", id="command-panel", markup=False)
                    yield FooterBar(id="transcript-footer")
                yield InspectorPane("", id="inspector-pane", markup=False)
            yield Static("", id="rail-strip", markup=False)
            yield PalettePopover(id="palette")
            yield Static("", id="notice-line", markup=False)
            with Container(id="composer-wrap"):
                with Horizontal(id="composer-row"):
                    yield Static(
                        Text("› ", style=f"bold {render.ACCENT}"),
                        id="composer-prompt",
                        markup=False,
                    )
                    yield CockpitComposer(
                        id="composer",
                        placeholder="Tulis prompt atau ketik / untuk command…",
                        show_line_numbers=False,
                        soft_wrap=True,
                    )
                    yield MascotBadge(
                        render_inline_mascot(
                            self.mascot_state, self.mascot_tick
                        ),
                        id="composer-mascot",
                        markup=False,
                    )
                yield HintBar(id="composer-hint")
            yield StatusBar(id="status-bar")

        def on_mount(self) -> None:
            self._unmounting = False
            self._widget_ready = True
            self._apply_theme_ui(replay=False)
            self._mount_worker()
            self._apply_layout_for_width(self.size.width)
            self._render_state_widgets()
            self._sync_palette()
            self._pump_events()
            self._pump_timer = self.set_interval(0.03, self._pump_events)
            self._tick_timer = self.set_interval(0.1, self._tick)
            self._mascot_timer = self.set_interval(0.55, self._tick_mascot)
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
                confirm_handler=self._request_confirmation,
                confirm_cancel=self._cancel_all_confirmations,
                mode=self._mode,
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
            self._ui_shutdown = True
            self._cancel_all_confirmations()
            self._dismiss_modal_quietly()
            worker = self.worker
            if worker is not None:
                worker.close()

        def on_unmount(self) -> None:
            self._unmounting = True
            self._ui_shutdown = True
            self._widget_ready = False
            for timer in (
                self._pump_timer,
                self._tick_timer,
                self._mascot_timer,
            ):
                if timer is not None:
                    try:
                        timer.stop()
                    except Exception:
                        pass
            self._pump_timer = None
            self._tick_timer = None
            self._mascot_timer = None
            self._cancel_all_confirmations()
            # Consume queued events into state only; widgets are already gone.
            for event in self.adapter.drain():
                reduce_event(self.state, event)
                self._processed_events.append(event)
            self._shutdown_worker()

        def on_exception(self, event: Any) -> None:
            self.last_error = _scrub(
                self._state_vault, f"UI error: {getattr(event, 'error', event)}"
            ).text
            self._ui_shutdown = True
            self._fail_closed_confirmations()

        def _handle_exception(self, error: Exception) -> None:
            # Any unhandled UI failure must never leave a worker stuck inside
            # a confirmation prompt: fail closed (deny) before Textual exits.
            try:
                self.last_error = _scrub(
                    self._state_vault, f"UI error: {error}"
                ).text
                self._ui_shutdown = True
                self._cancel_all_confirmations()
                self._dismiss_modal_quietly()
                self._shutdown_worker()
            except Exception:
                pass
            try:
                super()._handle_exception(error)
            except Exception:
                # Preserve fail-closed behavior even if the base handler fails.
                self.exit(1)

        def _fail_closed_confirmations(self) -> None:
            self._cancel_all_confirmations()
            self._dismiss_modal_quietly()

        async def action_quit(self) -> None:
            self._shutdown_worker()
            self.exit()

        def action_refresh_inspector(self) -> None:
            worker = self.worker
            if worker is not None:
                worker.request_snapshot()

        # --- theme, keymap & transcript search ---------------------------
        def _apply_theme_ui(self, *, replay: bool = False) -> None:
            try:
                self.screen.set_class(self.theme_name == "light", "theme-light")
            except Exception:
                pass
            if replay and self._widget_ready:
                self._replay_transcript()
                try:
                    self._render_state_widgets()
                except NoMatches:
                    pass

        def set_theme(self, name: str) -> str:
            normalized = render.set_theme(name)
            self.theme_name = normalized
            if self._widget_ready:
                self._apply_theme_ui(replay=True)
            return normalized

        def action_toggle_theme(self) -> None:
            if self._active_modal is not None or self._modal_pending_request is not None:
                return
            if self._text_modal_open():
                return
            target = "light" if self.theme_name == "dark" else "dark"
            self.set_theme(target)
            self._focus_composer()

        def _replay_transcript(self) -> None:
            try:
                transcript = self._transcript_widget()
            except NoMatches:
                return
            try:
                transcript.clear()
            except Exception:
                try:
                    transcript.lines.clear()
                except Exception:
                    pass
            self._stream_buffer = ""
            self._streamed_text = ""
            self._shown_vault_markers.clear()
            self._pending_tool_calls.clear()
            self._pending_tool_order.clear()
            self._shown_receipts.clear()
            self._shown_plan_signature = None
            self._plan_action_mode = False
            try:
                self._update_stream_live()
            except NoMatches:
                pass
            self._replaying = True
            try:
                for event in list(self._processed_events):
                    try:
                        self._render_event(event)
                    except NoMatches:
                        return
                    except Exception:
                        continue
            finally:
                self._replaying = False
            try:
                self._flush_stream_buffer()
            except NoMatches:
                pass

        def action_open_help(self) -> None:
            if self._active_modal is not None or self._modal_pending_request is not None:
                return
            if self._text_modal_open():
                return
            self.push_screen(HelpModal(), lambda _result: self._focus_composer())

        def _open_search_modal(self) -> None:
            if self._active_modal is not None or self._modal_pending_request is not None:
                return
            if self._text_modal_open():
                return

            def on_closed(result: Any) -> None:
                if isinstance(result, dict):
                    query = self._state_vault.scrub(
                        str(result.get("query") or "")
                    ).text.strip()
                    matches = list(result.get("matches") or [])
                    selected = int(result.get("selected") or 0)
                    self._search_matches = matches
                    self.state.search_query = query
                    self.state.search_match_count = len(matches)
                    self.state.search_match_index = (
                        max(0, min(selected, len(matches) - 1))
                        if matches
                        else 0
                    )
                    if matches:
                        self._scroll_to_search_match(
                            matches[self.state.search_match_index]
                        )
                    try:
                        self._render_state_widgets()
                    except NoMatches:
                        pass
                self._focus_composer()

            self.push_screen(
                SearchModal(
                    state=self.state,
                    initial_query=self.state.search_query,
                ),
                on_closed,
            )

        def action_open_search(self) -> None:
            self._open_search_modal()

        def _scroll_to_search_match(self, match: Any) -> None:
            try:
                transcript = self._transcript_widget()
            except NoMatches:
                return
            snippet = str(getattr(match, "snippet", "") or "").replace("...", "")
            fragment = snippet.strip()[:24]
            if not fragment:
                fragment = str(getattr(match, "line", "") or "").strip()[:24]
            if not fragment:
                return
            try:
                for index, strip in enumerate(transcript.lines):
                    if fragment in strip.text:
                        try:
                            transcript.scroll_to(
                                y=max(0, index - 2), animate=False
                            )
                        except Exception:
                            pass
                        return
            except Exception:
                return

        def _cycle_search(self, step: int) -> None:
            matches = self._search_matches
            if not matches:
                return
            current = int(self.state.search_match_index or 0)
            new_index = (current + int(step)) % len(matches)
            self.state.search_match_index = new_index
            self.state.search_match_count = len(matches)
            self._scroll_to_search_match(matches[new_index])
            try:
                self._render_state_widgets()
            except NoMatches:
                pass

        def action_search_next(self) -> None:
            if self._active_modal is not None or self._modal_pending_request is not None:
                return
            if self._text_modal_open():
                return
            self._cycle_search(1)

        def action_search_prev(self) -> None:
            if self._active_modal is not None or self._modal_pending_request is not None:
                return
            if self._text_modal_open():
                return
            self._cycle_search(-1)

        # --- pickers & preferences ---------------------------------------
        def _picker_guard(self) -> bool:
            return (
                self._active_modal is None
                and self._modal_pending_request is None
                and not self._text_modal_open()
            )

        def _notice(self, text: str) -> None:
            worker = self.worker
            if worker is not None:
                try:
                    worker._emit_local_notice(text)
                    return
                except Exception:
                    pass
            try:
                self.adapter(
                    tui_adapter.make_warning_event(
                        self._state_vault, text, source="cockpit"
                    )
                )
            except Exception:
                pass

        def _open_mode_switcher_modal(self) -> None:
            if not self._picker_guard():
                return

            def on_closed(command: Any) -> None:
                if command:
                    worker = self.worker
                    if worker is not None:
                        worker.command(str(command))
                self._focus_composer()

            self.push_screen(ModeSwitcherModal(), on_closed)

        def _open_new_session_modal(self) -> None:
            if not self._picker_guard():
                return

            def on_closed(choice: Any) -> None:
                if choice == "new":
                    worker = self.worker
                    if worker is not None:
                        worker.command("/new")
                elif choice == "pick":
                    self.action_open_sessions()
                    return
                self._focus_composer()

            self.push_screen(NewSessionModal(), on_closed)

        def _open_vault_inspector(self) -> None:
            self.set_inspector_tab("Receipts", open_overlay=True)

        def handle_pill_action(self, action: str, payload: Any = None) -> None:
            """Mouse/keyboard dispatch for clickable top/status/hint pills."""
            kind = str(action or "").strip()
            if not kind:
                return
            if kind == "top_lane":
                self._open_mode_switcher_modal()
            elif kind == "top_model":
                self.action_open_models()
            elif kind == "top_gateway":
                if self._picker_guard():
                    self._open_connect_modal(None, None)
            elif kind in {"status_ctx", "status_cache"}:
                self._open_command_overlay("context")
            elif kind == "status_usage":
                self._open_command_overlay("usage")
            elif kind == "status_vault":
                self._open_vault_inspector()
            elif kind == "status_session":
                self.action_open_sessions()
            elif kind == "status_busy":
                worker = self.worker
                if worker is not None:
                    worker.cancel_current_turn()
            elif kind == "hint_commands":
                self.toggle_palette_from_hint()
            elif kind == "hint_sidebar":
                self.action_toggle_inspector()
            elif kind == "hint_esc":
                self.action_dismiss_or_cancel()

        def open_chip_detail(self, chip: ChipDetail) -> None:
            if self._unmounting or self._ui_shutdown or not self._widget_ready:
                return
            if self._active_modal is not None or self._modal_pending_request is not None:
                return
            if self._text_modal_open():
                return
            self.last_chip_detail = chip
            try:
                modal = CommandOverlayModal(chip.title, chip.subtitle, chip.body)
                self.push_screen(modal, callback=lambda _r: self._focus_composer())
            except Exception:
                self.last_error = _scrub(
                    self._state_vault, "UI error: gagal menampilkan detail chip"
                ).text

        def handle_mascot_click(self) -> None:
            """Playful wink/bounce + sidebar toggle without stealing focus."""
            self.mascot_click_count += 1
            self._mascot_wink_until = time.monotonic() + 0.9
            self.mascot_tick += 1
            self._toggle_inspector_layout()
            self._update_mascot_widgets()

        def _mascot_winking(self) -> bool:
            return bool(self._mascot_wink_until and time.monotonic() < self._mascot_wink_until)

        def action_open_models(self) -> None:
            if not self._picker_guard():
                return
            worker = self.worker
            if worker is None:
                return
            try:
                rows = worker.list_models()
            except Exception as exc:
                self._notice(f"Gagal memuat daftar model: {exc}")
                return
            if not rows:
                self._notice("Pilih model: tidak ada binding model di config.")
                return
            items = [
                {
                    "label": f"{row.get('provider')}:{row.get('id')}",
                    "detail": f"[{row.get('role') or 'role'}]",
                    "value": f"{row.get('provider')}:{row.get('id')}",
                    "active": bool(row.get("active")),
                }
                for row in rows
            ]

            def on_closed(selection: Any) -> None:
                if selection:
                    worker.command(f"/model {selection}")
                self._focus_composer()

            self.push_screen(
                PickerModal(title="Pilih model", items=items), on_closed
            )

        def action_open_sessions(self) -> None:
            if not self._picker_guard():
                return
            worker = self.worker
            if worker is None:
                return
            try:
                rows = worker.list_sessions()
            except Exception as exc:
                self._notice(f"Gagal memuat daftar sesi: {exc}")
                return
            if not rows:
                self._notice("Pilih sesi: belum ada sesi di ledger.")
                return
            items = [
                {
                    "label": str(row.get("session_id") or ""),
                    "detail": f"{row.get('status') or '-'} · {row.get('detail') or ''}",
                    "value": str(row.get("session_id") or ""),
                    "active": bool(row.get("active")),
                }
                for row in rows
            ]

            def on_closed(selection: Any) -> None:
                if selection:
                    sid = str(selection)
                    if sid == self._session_id:
                        self._notice(f"Sesi {sid} sudah aktif.")
                    else:
                        self.switch_session(sid)
                self._focus_composer()

            self.push_screen(
                PickerModal(title="Pilih sesi", items=items), on_closed
            )

        def switch_session(self, session_id: str) -> bool:
            """Close the current worker session and mount a new one."""
            sid = str(session_id or "").strip()
            if not sid:
                return False
            if self.state.busy:
                self._notice("Tidak bisa ganti sesi saat turn berjalan.")
                return False
            old = self.worker
            self._ui_shutdown = True
            self._cancel_all_confirmations()
            self._dismiss_modal_quietly()
            if old is not None:
                try:
                    old.close()
                except Exception:
                    pass
            self.worker = None
            self._session_id = sid
            self._ui_shutdown = False
            self._unmounting = False
            self.adapter = tui_adapter.EventAdapter()
            self.state = CockpitState()
            self._processed_events.clear()
            self._stream_buffer = ""
            self._streamed_text = ""
            self._shown_vault_markers.clear()
            self._pending_tool_calls.clear()
            self._pending_tool_order.clear()
            self._shown_receipts.clear()
            self._shown_plan_signature = None
            self._plan_action_mode = False
            self._search_matches = []
            self._busy_started_at = None
            try:
                self._transcript_widget().clear()
            except Exception:
                pass
            try:
                self._update_stream_live()
            except Exception:
                pass
            self._mount_worker()
            try:
                self._render_state_widgets()
                self._sync_palette()
                self._pump_events()
            except NoMatches:
                pass
            return True

        def action_open_preferences(self) -> None:
            if not self._picker_guard():
                return

            def on_closed(result: Any) -> None:
                if isinstance(result, dict) and result.get("save"):
                    self._save_preference_theme(
                        str(result.get("theme") or self.theme_name)
                    )
                self._focus_composer()

            self.push_screen(
                PreferencesModal(
                    theme=self.theme_name,
                    source_label=self._config_source_label,
                    config_path=str(self._config_path),
                    workspace=self._config_workspace,
                ),
                on_closed,
            )

        def _save_preference_theme(self, theme: str) -> None:
            normalized = render.normalize_theme_name(theme)
            try:
                saved = save_tui_preferences(
                    self._config_path,
                    {"theme": normalized},
                    source=self._config_source,
                )
                self._config_path = saved
                if self._config_source == "package":
                    self._config_source = "global"
                    self._config_source_label = (
                        "global (~/.delta_harness/config.jsonc)"
                    )
                self.set_theme(normalized)
                self._notice(
                    f"Preferensi TUI disimpan ke {saved} (tema {normalized})."
                )
            except Exception as exc:
                self._notice(f"Preferensi gagal disimpan: {exc}")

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

        # --- confirmation modal bridge (worker thread <-> UI) ------------
        def _request_confirmation(self, prompt: str) -> bool:
            """Blocking confirm_fn: runs on a worker thread, default-deny."""
            if self._ui_shutdown or self._unmounting:
                return False
            cwd = ""
            worker = self.worker
            session = getattr(worker, "session", None)
            workspace = getattr(session, "workspace", None)
            if workspace is not None:
                try:
                    cwd = str(Path(workspace))
                except Exception:
                    cwd = str(workspace)
            elif self._workspace is not None:
                cwd = str(self._workspace)
            try:
                vault = getattr(session, "vault", None) or self._state_vault
                safe_prompt = vault.scrub(str(prompt)).text
                cwd = vault.scrub(cwd).text
            except Exception:
                safe_prompt = self._state_vault.scrub(str(prompt)).text
                cwd = self._state_vault.scrub(cwd).text
            with self._confirm_lock:
                self._confirm_seq += 1
                request_id = self._confirm_seq
                parsed = parse_confirmation_request(
                    safe_prompt, cwd=cwd, request_id=request_id
                )
                pending = _PendingConfirmation(request=parsed)
                self._pending_confirmations[request_id] = pending
            if self._ui_shutdown:
                self._resolve_confirmation(request_id, False)
                return False
            while True:
                if pending.event.wait(timeout=0.05):
                    break
                if self._ui_shutdown or self._unmounting:
                    self._resolve_confirmation(request_id, False)
                    return False
            with self._confirm_lock:
                self._pending_confirmations.pop(request_id, None)
                decision = bool(pending.decision) if pending.answered else False
            return decision

        def _resolve_confirmation(self, request_id: int, approved: bool) -> bool:
            with self._confirm_lock:
                pending = self._pending_confirmations.pop(int(request_id), None)
                if pending is None or pending.answered:
                    return False
                pending.decision = bool(approved)
                pending.answered = True
            pending.event.set()
            return True

        def _cancel_all_confirmations(self) -> None:
            with self._confirm_lock:
                pending_items = list(self._pending_confirmations.values())
                self._pending_confirmations.clear()
                for pending in pending_items:
                    if not pending.answered:
                        pending.decision = False
                        pending.answered = True
            for pending in pending_items:
                pending.event.set()

        def _dismiss_modal_quietly(self) -> None:
            modal = self._active_modal
            self._active_modal = None
            self._modal_pending_request = None
            self._modal_ready_seq = 0
            if modal is not None:
                try:
                    if modal.is_attached:
                        modal.dismiss(False)
                except Exception:
                    pass

        def _show_next_confirmation(self) -> None:
            if self._ui_shutdown or self._unmounting or not self._widget_ready:
                return
            if self._active_modal is not None or self._modal_pending_request is not None:
                return
            with self._confirm_lock:
                items = [
                    pending
                    for _request_id, pending in sorted(
                        self._pending_confirmations.items()
                    )
                    if not pending.answered
                ]
            if not items:
                return
            pending = items[0]
            self._modal_pending_request = pending.request
            try:
                header = render.render_confirmation_header(pending.request)
                detail = render.render_confirmation_detail(pending.request)
                meta = render.render_confirmation_meta(pending.request)
                modal = ConfirmationModal(
                    pending.request,
                    header=header,
                    detail=detail,
                    meta=meta,
                )
                self._active_modal = modal
                self.push_screen(modal, callback=self._on_confirmation_dismissed)
            except Exception:
                self._active_modal = None
                self._modal_pending_request = None
                self._resolve_confirmation(pending.request.request_id, False)
                self.last_error = _scrub(
                    self._state_vault, "UI error: gagal menampilkan modal konfirmasi"
                ).text
                self._fail_closed_confirmations()

        def _on_modal_mounted(self, modal: Any) -> None:
            if modal is not self._active_modal:
                return
            request = self._modal_pending_request
            if request is None:
                return
            self._modal_ready_seq = request.request_id
            self._modal_modal_ready = True
            # Keep focus on deny; a stray Enter right after mount must deny.
            try:
                modal.set_focus(modal.query_one("#confirm-deny", Button))
            except Exception:
                pass

        def _on_confirmation_dismissed(self, result: Any) -> None:
            modal = self._active_modal
            request = self._modal_pending_request
            self._active_modal = None
            self._modal_pending_request = None
            self._modal_ready_seq = 0
            self._modal_modal_ready = False
            approved = result is True
            if modal is not None and not bool(getattr(modal, "_decided", False)):
                approved = False
            if request is not None:
                self._resolve_confirmation(request.request_id, approved)
            self._focus_composer()
            self._show_next_confirmation()

        def handle_modal_decision(self, request_id: int, approved: bool) -> None:
            """Called by a modal button; stale/not-ready modals always deny."""
            request = self._modal_pending_request
            modal = self._active_modal
            if request is None or modal is None:
                return
            if request.request_id != int(request_id):
                return
            if not self._modal_modal_ready:
                approved = False
            elif approved and self._modal_ready_seq != request.request_id:
                approved = False
            decided = bool(getattr(modal, "_decided", False))
            if decided:
                return
            try:
                modal._decided = True
            except Exception:
                pass
            try:
                if getattr(modal, "is_attached", False):
                    modal.dismiss(bool(approved))
                else:
                    self._on_confirmation_dismissed(bool(approved))
            except Exception:
                self._on_confirmation_dismissed(False)

        def handle_confirmation_key(self, key: str) -> bool:
            """Modal key handling; Esc or Enter without a deliberate choice denies."""
            modal = self._active_modal
            request = self._modal_pending_request
            if modal is None or request is None:
                return False
            normalized = str(key or "").lower()
            if normalized in {"escape", "enter"}:
                self.handle_modal_decision(request.request_id, False)
                return True
            if normalized in {"left", "right", "up", "down", "tab", "shift+tab"}:
                try:
                    if normalized in {"left", "up", "shift+tab"}:
                        modal.focus_previous()
                    else:
                        modal.focus_next()
                except Exception:
                    pass
                return True
            return False

        # --- plan card actions --------------------------------------------
        def _plan_enabled(self) -> bool:
            state = self.state
            return bool(
                state.plan_id
                and str(state.plan_status or "").lower() == "draft"
                and state.plan_awaiting_approval
                and not self._plan_action_mode
            )

        def _render_plan_card(self) -> None:
            try:
                slot = self.query_one("#plan-card-slot")
            except NoMatches:
                return
            state = self.state
            if not state.plan_id:
                slot.set_class(False, "has-plan")
                return
            signature = (
                str(state.plan_id),
                int(state.plan_version),
                str(state.plan_status),
            )
            enabled = self._plan_enabled()
            try:
                existing = slot.query_one(PlanCard)
            except NoMatches:
                existing = None
            if existing is None:
                slot.remove_children()
                slot.mount(
                    PlanCard(
                        plan_id=state.plan_id,
                        version=state.plan_version,
                        status=state.plan_status,
                        enabled=enabled,
                    )
                )
            else:
                existing.set_plan_state(
                    plan_id=state.plan_id,
                    version=state.plan_version,
                    status=state.plan_status,
                    enabled=enabled,
                )
            slot.set_class(True, "has-plan")
            self._shown_plan_signature = signature

        def handle_plan_action(self, action: str) -> bool:
            if not self._plan_enabled():
                return False
            normalized = str(action or "").strip().lower()
            if normalized == "build":
                self._plan_action_mode = True
                self._render_plan_card()
                worker = self.worker
                if worker is not None:
                    worker.command("/build")
                self._focus_composer()
                return True
            if normalized == "cancel":
                self._plan_action_mode = True
                self._render_plan_card()
                worker = self.worker
                if worker is not None:
                    worker.command("/cancel")
                self._focus_composer()
                return True
            if normalized == "revise":
                try:
                    composer = self._composer_widget()
                    existing = str(composer.text or "").strip()
                    if existing and not existing.startswith("/"):
                        composer.value = f"/revise {existing}"
                    elif existing.lower().startswith("/revise"):
                        composer.value = existing + (
                            "" if existing.endswith(" ") else " "
                        )
                    else:
                        composer.value = "/revise "
                    composer.focus()
                    try:
                        composer.move_cursor(composer.document.end)
                    except Exception:
                        pass
                except Exception:
                    return False
                return True
            return False

        def on_button_pressed(self, event: Any) -> None:
            button_id = str(getattr(event.button, "id", "") or "")
            if button_id in {"plan-approve", "plan-revise", "plan-cancel"}:
                event.stop()
                mapping = {
                    "plan-approve": "build",
                    "plan-revise": "revise",
                    "plan-cancel": "cancel",
                }
                self.handle_plan_action(mapping[button_id])
                return
            if button_id in {"confirm-allow", "confirm-deny"}:
                event.stop()
                request = self._modal_pending_request
                if request is None:
                    return
                approved = (
                    button_id == "confirm-allow"
                    and self._modal_modal_ready
                    and self._modal_ready_seq == request.request_id
                )
                self.handle_modal_decision(request.request_id, approved)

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
            self._update_inspector_widget(reset_scroll=True)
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
            if row_index == 2:
                for label, start, end in render.inspector_deep_tab_layout():
                    if start <= column < end:
                        self.set_inspector_tab(label)
                        return
            self._focus_composer()

        def scroll_inspector(self, delta: int) -> bool:
            try:
                pane = self.query_one("#inspector-pane", InspectorPane)
            except NoMatches:
                return False
            if not pane.display:
                return False
            try:
                if pane.max_scroll_y <= 0:
                    return False
                pane.scroll_relative(y=int(delta), animate=False)
                return True
            except Exception:
                return False

        def _inspector_page_step(self) -> int:
            try:
                pane = self.query_one("#inspector-pane", InspectorPane)
                height = int(pane.size.height or pane.region.height or 12)
            except Exception:
                height = 12
            return max(3, height - 3)

        def action_inspector_page_up(self) -> None:
            if self._active_modal is not None or self._modal_pending_request is not None:
                return
            self.scroll_inspector(-self._inspector_page_step())

        def action_inspector_page_down(self) -> None:
            if self._active_modal is not None or self._modal_pending_request is not None:
                return
            self.scroll_inspector(self._inspector_page_step())

        def _toggle_inspector_layout(self) -> None:
            if self.layout_tier == "wide":
                self._inspector_wide_open = not self._inspector_wide_open
            else:
                self._inspector_overlay_open = not self._inspector_overlay_open
            self._refresh_layout_classes()

        def action_toggle_inspector(self) -> None:
            self._toggle_inspector_layout()
            self._focus_composer()

        def action_tab_kapsul(self) -> None:
            self.set_inspector_tab("Kapsul", open_overlay=True)

        def action_tab_ledger(self) -> None:
            self.set_inspector_tab("Ledger", open_overlay=True)

        def action_tab_receipts(self) -> None:
            self.set_inspector_tab("Receipts", open_overlay=True)

        def action_tab_usage(self) -> None:
            self.set_inspector_tab("Usage", open_overlay=True)

        def action_tab_plan(self) -> None:
            self.set_inspector_tab("Plan", open_overlay=True)

        def action_tab_learn(self) -> None:
            self.set_inspector_tab("Learn", open_overlay=True)

        def action_tab_check(self) -> None:
            self.set_inspector_tab("Check", open_overlay=True)

        def action_tab_agent(self) -> None:
            self.set_inspector_tab("Agent", open_overlay=True)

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
                widget = self.query_one("#palette", PalettePopover)
            except NoMatches:
                return
            widget.set_class(bool(self.palette_visible), "palette-open")
            try:
                self.screen.set_class(bool(self.palette_visible), "palette-open")
            except Exception:
                pass
            widget.update_palette(
                self.palette_items,
                self.palette_index,
                self.palette_query,
                max_items=8,
                visible=bool(self.palette_visible),
            )

        def hover_palette_command(self, command: PaletteCommand) -> None:
            for index, item in enumerate(self.palette_items):
                if item.name == command.name:
                    if index != self.palette_index:
                        self.palette_index = index
                        self._update_palette_widget()
                    return

        def activate_palette_command(self, command: PaletteCommand) -> None:
            """Single click on a palette row runs the command immediately."""
            self._palette_forced = False
            self._palette_suppressed_text = None
            name = str(command.name or "").strip()
            if not name:
                return
            if "<" in command.usage:
                try:
                    composer = self._composer_widget()
                    composer.value = name + " "
                    composer.focus()
                except NoMatches:
                    pass
                self._sync_palette()
                return
            self.submit_composer_text(name)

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
            if self._active_modal is not None or self._modal_pending_request is not None:
                request = self._modal_pending_request
                if request is not None:
                    self.handle_modal_decision(request.request_id, False)
                return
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

        def toggle_palette_from_hint(self) -> None:
            if self.palette_visible:
                self._palette_forced = False
                self._palette_suppressed_text = self._composer_text()
            else:
                self._palette_forced = True
                self._palette_suppressed_text = None
            self._sync_palette()
            self._focus_composer()

        def action_toggle_palette(self) -> None:
            if self._palette_forced and self.palette_visible:
                self._palette_forced = False
                self._palette_suppressed_text = self._composer_text()
            else:
                self._palette_forced = True
                self._palette_suppressed_text = None
            self._sync_palette()
            self._focus_composer()

        def _text_modal_open(self) -> bool:
            try:
                return isinstance(
                    self.screen,
                    (
                        HelpModal,
                        SearchModal,
                        PickerModal,
                        PreferencesModal,
                        CommandOverlayModal,
                        ModeSwitcherModal,
                        NewSessionModal,
                        ConnectModal,
                        ConnectModelModal,
                        ConnectProviderModal,
                        ConnectCustomModal,
                        ConnectUrlModal,
                    ),
                )
            except Exception:
                return False

        def action_dismiss_or_cancel(self) -> None:
            if self._active_modal is not None or self._modal_pending_request is not None:
                request = self._modal_pending_request
                if request is not None:
                    self.handle_modal_decision(request.request_id, False)
                else:
                    self._dismiss_modal_quietly()
                return
            try:
                current = self.screen
            except Exception:
                current = None
            if isinstance(
                current,
                (
                    HelpModal,
                    SearchModal,
                    PickerModal,
                    PreferencesModal,
                    CommandOverlayModal,
                    ModeSwitcherModal,
                    NewSessionModal,
                    ConnectModal,
                    ConnectModelModal,
                    ConnectProviderModal,
                    ConnectCustomModal,
                    ConnectUrlModal,
                ),
            ):
                for method_name in ("action_cancel", "action_close"):
                    method = getattr(current, method_name, None)
                    if callable(method):
                        try:
                            method()
                        except Exception:
                            pass
                        return
                try:
                    current.dismiss(None)
                except Exception:
                    pass
                return
            if self._close_palette():
                return
            if self.state.command_panel_open:
                self.close_command_panel()
                return
            if self.dismiss_transient_notice():
                self._focus_composer()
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
                name = parsed[0]
                args = parsed[1].strip()
                if name == "/connect":
                    parts = args.split()
                    provider = parts[0] if parts else None
                    auth_name = parts[1] if len(parts) > 1 else None
                    self._open_connect_modal(provider, auth_name)
                    return
                if name == "/model" and not args:
                    self.action_open_models()
                    return
                if name == "/session":
                    if args:
                        self.switch_session(args.split()[0])
                    else:
                        self.action_open_sessions()
                    return
                if name == "/new" and not args:
                    self._open_new_session_modal()
                    return
                worker.command(text)
            else:
                worker.prompt(text)

        def _push_connect_screen(self, screen: Any, callback: Any) -> None:
            if self._unmounting or self._ui_shutdown:
                return
            try:
                self.push_screen(screen, callback)
            except Exception:
                return

        def _open_connect_modal(
            self, provider: str | None, auth_name: str | None
        ) -> None:
            worker = self.worker
            if worker is None:
                return
            if provider:
                self._start_connect_provider(provider, auth_name)
                return
            try:
                choices = worker.connect_providers()
            except Exception:
                choices = []

            def on_provider(result: Any) -> None:
                if isinstance(result, dict):
                    name = str(result.get("provider") or "").strip()
                    if name:
                        self._start_connect_provider(name, auth_name)
                        return
                self._focus_composer()

            self._push_connect_screen(
                ConnectProviderModal(choices=list(choices)),
                on_provider,
            )

        def _start_connect_provider(
            self, provider: str, auth_name: str | None
        ) -> None:
            clean = str(provider or "").strip()
            if not clean:
                self._focus_composer()
                return
            if clean.lower() == "custom":
                def on_custom(result: Any) -> None:
                    if isinstance(result, dict):
                        self._open_connect_url_modal(
                            str(result.get("provider") or "").strip(),
                            auth_name,
                            protocol=str(result.get("protocol") or ""),
                            custom=True,
                        )
                        return
                    self._focus_composer()

                self._push_connect_screen(ConnectCustomModal(), on_custom)
                return
            self._open_connect_url_modal(
                clean, auth_name, protocol=None, custom=False
            )

        def _open_connect_url_modal(
            self,
            provider: str,
            auth_name: str | None,
            *,
            protocol: str | None = None,
            custom: bool = False,
        ) -> None:
            worker = self.worker
            if worker is None:
                return
            context: dict[str, Any] = {}
            try:
                context = worker.connect_context(
                    provider, auth_name, protocol=protocol, custom=custom
                )
            except Exception:
                context = {}
            resolved_provider = str(context.get("provider") or provider)
            resolved_auth = str(
                context.get("auth_name") or auth_name or resolved_provider
            )
            base_url = str(context.get("base_url") or "")
            resolved_protocol = str(
                context.get("protocol") or protocol or "openai-compatible"
            )
            official_url = context.get("official_url")
            warning = context.get("warning")
            existing_model = str(context.get("existing_model") or "")

            def on_url(result: Any) -> None:
                if not isinstance(result, dict):
                    self._focus_composer()
                    return
                self._open_connect_key_modal(
                    str(result.get("provider") or resolved_provider),
                    str(result.get("auth_name") or resolved_auth),
                    str(result.get("base_url") or ""),
                    protocol=str(
                        result.get("protocol") or resolved_protocol
                    ),
                    custom=bool(result.get("custom")) or custom,
                    existing_model=existing_model,
                )

            self._push_connect_screen(
                ConnectUrlModal(
                    provider=resolved_provider,
                    auth_name=resolved_auth,
                    base_url=base_url,
                    official_url=official_url if isinstance(official_url, str) else None,
                    protocol=resolved_protocol,
                    custom=custom,
                    warning=warning if isinstance(warning, str) else None,
                ),
                on_url,
            )

        def _open_connect_key_modal(
            self,
            provider: str,
            auth_name: str,
            base_url: str,
            *,
            protocol: str,
            custom: bool,
            existing_model: str,
        ) -> None:
            worker = self.worker
            if worker is None:
                return
            try:
                existing_usable = worker.connect_key_usable(
                    provider, auth_name, base_url
                )
            except Exception:
                existing_usable = False

            def on_key(result: Any) -> None:
                if not isinstance(result, dict):
                    self._focus_composer()
                    return
                secret = str(result.get("api_key") or "")
                keep_existing = bool(result.get("keep_existing"))
                if not secret and not keep_existing:
                    try:
                        worker._emit_local_notice(
                            "Connect dibatalkan: API key kosong."
                        )
                    except Exception:
                        pass
                    self._focus_composer()
                    return
                fetch_key = secret
                if secret:
                    try:
                        worker.connect_credential(
                            provider,
                            auth_name,
                            secret,
                            base_url=base_url,
                        )
                    except Exception as exc:
                        try:
                            worker._emit_local_notice(
                                f"Connect gagal: {exc}"
                            )
                        except Exception:
                            pass
                        self._focus_composer()
                        return
                else:
                    try:
                        fetch_key = worker.connect_secret(
                            auth_name, base_url
                        )
                    except Exception:
                        fetch_key = ""
                secret_holder = [fetch_key]
                fetch_key = ""

                def fetch_models() -> None:
                    key = secret_holder[0] if secret_holder else None
                    try:
                        models = onboarding.fetch_provider_models(
                            provider,
                            base_url,
                            key,
                            protocol=protocol,
                        )
                    except Exception:
                        models = []
                    finally:
                        secret_holder[0] = ""
                    if self._unmounting or self._ui_shutdown:
                        return
                    try:
                        self.call_from_thread(
                            self._open_connect_model_modal,
                            provider,
                            auth_name,
                            models,
                            existing_model,
                            base_url,
                            protocol,
                        )
                    except Exception:
                        # App may have shut down between fetch and UI.
                        return

                threading.Thread(
                    target=fetch_models,
                    name="delta-connect-models",
                    daemon=True,
                ).start()
                self._focus_composer()

            self._push_connect_screen(
                ConnectModal(
                    provider=provider,
                    auth_name=auth_name,
                    base_url=base_url,
                    protocol=protocol,
                    existing_usable=existing_usable,
                ),
                on_key,
            )

        def _open_connect_model_modal(
            self,
            provider: str,
            auth_name: str,
            models: list[str],
            existing_model: str = "",
            base_url: str = "",
            protocol: str = "",
        ) -> None:
            if self._unmounting or self._ui_shutdown:
                return
            worker = self.worker
            if worker is None:
                return

            def on_model_closed(result: Any) -> None:
                if isinstance(result, dict):
                    model_id = result.get("model_id")
                    try:
                        worker.apply_connect(
                            str(result.get("provider") or provider),
                            str(result.get("auth_name") or auth_name),
                            str(model_id).strip() if model_id else None,
                            base_url=base_url or None,
                            protocol=protocol or None,
                        )
                    except Exception as exc:
                        try:
                            worker._emit_local_notice(f"Connect gagal: {exc}")
                        except Exception:
                            pass
                self._focus_composer()

            try:
                self.push_screen(
                    ConnectModelModal(
                        provider=provider,
                        auth_name=auth_name,
                        models=list(models),
                        existing_model=existing_model,
                    ),
                    on_model_closed,
                )
            except Exception:
                # Shutdown race: ignore a modal push after unmount.
                return

        # --- event pump & rendering --------------------------------------
        def _pump_events(self) -> None:
            if self._unmounting:
                return
            events = self.adapter.drain(self.MAX_EVENTS_PER_PUMP)
            if events:
                for event in events:
                    reduce_event(self.state, event)
                    self._processed_events.append(event)
                if int(self.state.notice_seq) != self._notice_seq_seen:
                    self._notice_seq_seen = int(self.state.notice_seq)
                    self._notice_expires_at = time.monotonic() + 4.0
                self._sync_busy_clock()
                try:
                    for event in events:
                        self._render_event(event)
                    self._render_state_widgets()
                except NoMatches:
                    # The screen may finish unmounting between a timer tick and
                    # its callback during shutdown.
                    self._unmounting = True
                    self._fail_closed_confirmations()
                    return
                except Exception:
                    self._fail_closed_confirmations()
                    self._unmounting = True
                    raise
            try:
                self._show_next_confirmation()
            except Exception:
                self.last_error = _scrub(
                    self._state_vault, "UI error: gagal menampilkan modal konfirmasi"
                ).text
                self._fail_closed_confirmations()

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

        # --- mascot + welcome hero ----------------------------------------
        def _workspace_label(self) -> str:
            raw = ""
            if self._workspace is not None:
                raw = str(self._workspace)
            if not raw:
                raw = str(self._config_workspace or "")
            raw = raw.strip()
            if not raw:
                return render.UNKNOWN
            try:
                name = Path(raw).name
            except Exception:
                name = ""
            label = name or raw
            try:
                label = self._state_vault.scrub(label).text
            except Exception:
                pass
            return label

        def _has_messages(self) -> bool:
            report_kinds = {
                "context",
                "usage",
                "model",
                "mode",
                "effort",
                "report",
            }
            for entry in self.state.transcript:
                if entry.kind not in report_kinds:
                    return True
            return False

        def _sync_mascot_state(self) -> None:
            state = self.state
            if state.busy:
                activity = (
                    bool(self._stream_buffer)
                    or bool(self._pending_tool_order)
                    or any(
                        entry.kind == "assistant" and entry.streaming
                        for entry in state.transcript[-2:]
                    )
                )
                self.mascot_state = "working" if activity else "thinking"
            elif state.last_turn_ok is True and int(state.turn_counter or 0) > 0:
                self.mascot_state = "done"
            else:
                self.mascot_state = "idle"

        def _update_hero_widget(self) -> None:
            try:
                hero = self.query_one("#hero", Static)
            except NoMatches:
                return
            if self._has_messages():
                hero.add_class("hidden")
                hero.update(Text(""))
            else:
                hero.remove_class("hidden")
                hero.update(
                    render.render_hero(
                        self.state,
                        workspace=self._workspace_label(),
                        mascot_state=self.mascot_state,
                        tick=self.mascot_tick,
                        wink=self._mascot_winking(),
                    )
                )

        def _update_mascot_widgets(self) -> None:
            try:
                self.query_one("#composer-mascot", Static).update(
                    render_inline_mascot(
                        self.mascot_state,
                        self.mascot_tick,
                        wink=self._mascot_winking(),
                    )
                )
            except NoMatches:
                pass
            self._update_hero_widget()

        def _tick_mascot(self) -> None:
            if self._unmounting or not self._widget_ready:
                return
            self.mascot_tick += 1
            self._sync_mascot_state()
            self._update_mascot_widgets()

        # --- centered command overlay (/context, /usage) ------------------
        def _open_command_overlay(self, kind: str) -> None:
            if self._unmounting or self._ui_shutdown or not self._widget_ready:
                return
            if (
                self._active_modal is not None
                or self._modal_pending_request is not None
            ):
                return
            if self._text_modal_open():
                return
            if kind == "context":
                modal = CommandOverlayModal(
                    "Rincian Konteks",
                    "/context · lokal tanpa LLM",
                    render.render_context_overlay(self.state),
                )
            else:
                modal = CommandOverlayModal(
                    "Laporan Usage",
                    "/usage · lokal",
                    render.render_usage_overlay(self.state),
                )
            try:
                self.push_screen(
                    modal, callback=self._on_command_overlay_dismissed
                )
            except Exception:
                self.last_error = _scrub(
                    self._state_vault,
                    "UI error: gagal menampilkan overlay command",
                ).text

        def _on_command_overlay_dismissed(self, _result: Any) -> None:
            # /context and /usage never populate the legacy bottom panel; only
            # clear the modal state so no duplicate render can linger.
            if (
                self.state.command_panel_open
                and self.state.command_panel_kind in {"context", "usage"}
            ):
                self.state.command_panel_open = False
                try:
                    self._update_command_panel_widget()
                except NoMatches:
                    pass
            self._focus_composer()

        def _tick(self) -> None:
            if self._unmounting:
                return
            wink_until = float(getattr(self, "_mascot_wink_until", 0.0) or 0.0)
            if wink_until and time.monotonic() >= wink_until:
                self._mascot_wink_until = 0.0
                try:
                    self._update_mascot_widgets()
                except NoMatches:
                    return
            expired_now = False
            if (
                self.state.cache_expires_at is not None
                and str(self.state.cache_status or "") in {"hit", "written"}
                and time.time() >= float(self.state.cache_expires_at)
            ):
                self.state.cache_status = "expired"
                expired_now = True
            cache_ticking = (
                self.state.cache_expires_at is not None
                and str(self.state.cache_status or "") in {"hit", "written"}
            )
            notice_active = bool(
                str(getattr(self.state, "notice_text", "") or "").strip()
            )
            notice_expires = float(getattr(self, "_notice_expires_at", 0.0) or 0.0)
            if notice_active and time.monotonic() >= notice_expires > 0:
                # Transient notices live in a small dedicated line and vanish
                # after a short TTL; the transcript does not accumulate them.
                self.state.notice_text = ""
                self.state.notice_level = ""
                self.state.notice_source = ""
                notice_active = False
                try:
                    self._update_notice_widget()
                except NoMatches:
                    pass
            if not self.state.busy and not cache_ticking and not expired_now and not notice_active:
                return
            if self.state.busy:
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
            try:
                self.query_one("#status-bar", StatusBar).update_state(
                    state,
                    spinner=spinner,
                    elapsed_seconds=elapsed,
                    width=self._current_width(),
                )
            except Exception:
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
            try:
                self.query_one("#transcript-footer", FooterBar).update_state(
                    state,
                    spinner=spinner,
                    elapsed_seconds=elapsed,
                    width=max(24, self._current_width() - 4),
                )
            except Exception:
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

        def _write_chip(self, block: Any, chip: ChipDetail) -> None:
            if block is None:
                return
            try:
                widget = self._transcript_widget()
                if isinstance(widget, TranscriptPane):
                    widget.write_chip(block, chip)
                    return
                widget.write(block, expand=True)
            except Exception:
                pass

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

        def _emit_new_vault_markers(
            self, text: str, *, source: str = "generic"
        ) -> None:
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
                self._write_block(
                    render.render_vault_card(new_markers, source=source)
                )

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
                self._emit_new_vault_markers(text, source="assistant")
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
                block = render.render_tool_chip(
                    event.tool_name.text,
                    event.arguments.text,
                    "",
                    finished=False,
                )
                self._write_chip(
                    block,
                    ChipDetail(
                        title=event.tool_name.text or "tool",
                        subtitle="tool call · belum selesai",
                        body=render.render_tool_detail(
                            event.tool_name.text,
                            event.arguments.text,
                            "",
                        ),
                        kind="tool_call",
                    ),
                )
                self._emit_new_vault_markers(
                    event.arguments.text, source="tool_call"
                )
            self._pending_tool_order.clear()

        def _receipt_detail_for(self, receipt_id: str) -> Any | None:
            rid = str(receipt_id or "").strip()
            if not rid:
                return None
            for item in getattr(self.state, "receipt_details", []) or []:
                if str(getattr(item, "receipt_id", "") or "") == rid:
                    return item
            return None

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
            details = self._receipt_detail_for(rid)
            body = render.render_receipt_detail(
                rid, pointer, tool_name, details=details
            )
            self._write_chip(
                render.render_receipt_chip(rid, pointer, tool_name),
                ChipDetail(
                    title=f"Receipt {rid}",
                    subtitle=tool_name or "receipt · klik untuk detail",
                    body=body,
                    kind="receipt",
                ),
            )
            self._emit_new_vault_markers(pointer, source="receipt")
            return True

        def _render_tool_result(self, event: ev.ToolResultEvent) -> None:
            tool_name = event.tool_name.text
            text = event.text.text
            call = self._pop_tool_call(str(event.call_id.text))
            arguments = call.arguments.text if call is not None else ""
            if call is not None:
                self._emit_new_vault_markers(
                    arguments, source="tool_call"
                )
            pointers = tui_adapter.extract_receipt_markers(text)
            if pointers:
                for rid, pointer in pointers:
                    self._render_receipt(rid, pointer, tool_name)
                self._emit_new_vault_markers(text, source="tool")
                return
            error_code = ""
            if not event.ok:
                error_code, _message = render.parse_tool_error(text)
            token_estimate = max(1, len(text) // 4)
            chip = render.render_tool_chip(
                tool_name,
                arguments,
                text,
                ok=bool(event.ok),
                error_code=error_code,
                token_estimate=token_estimate,
            )
            detail = render.render_tool_detail(
                tool_name,
                arguments,
                text,
                ok=bool(event.ok),
                error_code=error_code,
                token_estimate=token_estimate,
            )
            self._write_chip(
                chip,
                ChipDetail(
                    title=tool_name or "tool",
                    subtitle="ok · klik untuk detail" if event.ok else (error_code or "error"),
                    body=detail,
                    kind="tool",
                ),
            )
            self._emit_new_vault_markers(text, source="tool")

        def _render_plan_event(self, event: ev.PlanEvent) -> None:
            plan_id = event.plan_id.text
            version = int(event.version)
            status = event.status.text
            markdown = event.plan_markdown.text
            targets = [item.text for item in event.target_files]
            self._plan_action_mode = False
            # The Planner response is usually the plan markdown itself.  Drop
            # the buffered live copy so the plan card is rendered exactly once.
            if self._stream_buffer:
                buffer = self._stream_buffer.strip()
                md = markdown.strip()
                if md and (buffer == md or md in buffer or buffer in md):
                    self._stream_buffer = ""
                    self._streamed_text = markdown
                    self._update_stream_live()
                else:
                    self._flush_stream_buffer()
            previous = self._shown_plan_signature
            new_signature = (plan_id, version, status)
            if (
                previous is not None
                and previous[0] == plan_id
                and previous[1] == version
            ):
                if previous[2] != status:
                    self._write_block(
                        render.render_warning_card(
                            "plan",
                            f"{plan_id} v{version} status: {status}",
                        )
                    )
                self._shown_plan_signature = new_signature
            else:
                self._shown_plan_signature = new_signature
                self._write_block(
                    render.render_plan_card(
                        plan_id,
                        version,
                        status,
                        markdown,
                        targets,
                        require_plan_approval=event.require_plan_approval,
                        token_estimate=event.token_estimate,
                        awaiting_approval=event.awaiting_approval,
                    )
                )
                self._emit_new_vault_markers(markdown, source="plan")
            self._render_plan_card()

        def _render_event(self, event: ev.UIEvent) -> None:
            if isinstance(event, ev.PlanEvent):
                self._render_plan_event(event)
                return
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
                self._emit_new_vault_markers(event.text.text, source="user")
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
                if getattr(event, "transient", False):
                    # Transient notices are rendered in the dedicated notice
                    # line, never appended as repeated warning cards.
                    return
                self._write_block(
                    render.render_warning_card(
                        event.source, event.text.text, level=event.level
                    )
                )
                self._emit_new_vault_markers(event.text.text, source="warning")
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
                self._emit_new_vault_markers(event.line.text, source="router")
            elif isinstance(event, ev.ReportEvent):
                self._flush_stream_buffer()
                if event.kind in {"context", "usage"}:
                    # Modal-only commands: never populate #command-panel behind
                    # the centered overlay, and never flood the transcript.
                    if (
                        not self._replaying
                        and not self._unmounting
                    ):
                        self._open_command_overlay(event.kind)
                elif event.kind in {"model", "mode", "effort"}:
                    # Non-modal reports stay in the dedicated command panel.
                    self._emit_new_vault_markers(
                        event.text.text, source="report"
                    )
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
                        self._emit_new_vault_markers(text, source="warning")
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
                        self._emit_new_vault_markers(text, source="assistant")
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

        def _update_inspector_widget(self, *, reset_scroll: bool = False) -> None:
            try:
                self.query_one("#inspector-pane", InspectorPane).set_state(
                    self.state,
                    self._inspector_tab,
                    reset_scroll=reset_scroll,
                )
            except NoMatches:
                pass

        def _current_width(self) -> int:
            width = int(self._layout_width or 0)
            return width if width > 0 else 120

        def _update_command_panel_widget(self) -> None:
            try:
                slot = self.query_one("#command-panel-slot")
                panel = self.query_one("#command-panel", Static)
            except NoMatches:
                return
            state = self.state
            modal_overlay_kind = state.command_panel_kind in {"context", "usage"}
            if (
                state.command_panel_open
                and state.command_panel_text
                and not modal_overlay_kind
            ):
                panel.update(render.render_command_panel(state))
                slot.set_class(True, "has-panel")
            else:
                panel.update(Text(""))
                slot.set_class(False, "has-panel")

        def _update_notice_widget(self) -> None:
            try:
                widget = self.query_one("#notice-line", Static)
            except NoMatches:
                return
            state = self.state
            text = render.render_notice_line(state)
            widget.update(text)
            widget.set_class(bool(str(text).strip()), "has-notice")

        def close_command_panel(self) -> bool:
            """Close the dedicated command panel (Esc); returns True if open."""
            if not self.state.command_panel_open:
                return False
            self.state.command_panel_open = False
            self._update_command_panel_widget()
            self._focus_composer()
            return True

        def dismiss_transient_notice(self) -> bool:
            if not str(self.state.notice_text or "").strip():
                return False
            self.state.notice_text = ""
            self._update_notice_widget()
            return True

        def _render_state_widgets(self) -> None:
            state = self.state
            self._sync_mascot_state()
            spinner = self._spinner_frame()
            elapsed = self._elapsed_seconds()
            width = self._current_width()
            try:
                self.query_one("#top-bar", TopBar).update_state(
                    state, width=width
                )
            except Exception:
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
            try:
                self.query_one("#inspector-pane", InspectorPane).set_state(
                    state, self._inspector_tab
                )
            except Exception:
                pass
            try:
                self.query_one("#transcript-footer", FooterBar).update_state(
                    state,
                    spinner=spinner,
                    elapsed_seconds=elapsed,
                    width=max(24, self._current_width() - 4),
                )
            except Exception:
                self.query_one("#transcript-footer", Static).update(
                    render.render_footer_text(
                        state,
                        spinner=spinner,
                        elapsed_seconds=elapsed,
                        width=max(24, self._current_width() - 4),
                    )
                )
            self._update_mascot_widgets()
            try:
                self.query_one("#status-bar", StatusBar).update_state(
                    state,
                    spinner=spinner,
                    elapsed_seconds=elapsed,
                    width=width,
                )
            except Exception:
                self.query_one("#status-bar", Static).update(
                    render.render_status_bar(
                        state,
                        spinner=spinner,
                        elapsed_seconds=elapsed,
                        width=width,
                    )
                )
            self._update_command_panel_widget()
            self._update_notice_widget()
            self._update_palette_widget()
            self._render_plan_card()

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
                    max_items=8,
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
    mode: str | None = None,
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
        mode=mode,
    )
    app.run()
