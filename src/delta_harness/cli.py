"""DeltaHarness CLI/TUI: single-lane loop, token meter, status (FR-15)."""

from __future__ import annotations

import asyncio
import hashlib
import inspect
import json
import os
import re
import sqlite3
import sys
import uuid
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from typing import Any, Optional

import typer
from rich.console import Console
from rich.panel import Panel

from delta_harness import __version__, awareness, usage as usage_mod
from delta_harness.compiler import jit_rules, repo_map
from delta_harness.compiler.precompile import collect_precompile_metrics
from delta_harness.compiler.vault import LocalTokenVault, ScrubbedText
from delta_harness.config import find_config, load_config
from delta_harness.guard import (
    BudgetGuard,
    GuardViolation,
    RepeatedErrorLoop,
    normalize_error,
)
from delta_harness.ledger import capsule, db, epoch
from delta_harness.router import (
    API_KEY_ENV,
    NineRouterClient,
    RouterError,
    RouterHTTPError,
    api_key_issue,
    resolve_model_binding,
)
from delta_harness.tools import (
    LOCKED_TOOL_NAMES,
    FileRefNotFound,
    ToolError,
    inspect_receipt,
    patch_symbol,
    read_file,
    read_zoom,
    rehydrate_ref,
    replace_text,
    ripgrep,
    shell,
    tool_schemas,
    write_file,
)
from delta_harness.tools.path_guard import PathGuard
from delta_harness.tools.receipts import ReceiptNotFound

app = typer.Typer(
    name="delta-harness",
    help=f"DeltaHarness v{__version__} - token-saving single-lane coding harness.",
    add_completion=False,
    no_args_is_help=False,
)

def build_system_prompt(visible_tool_names: Sequence[str]) -> str:
    """Build the system prompt from the tools actually exposed to the model."""
    names = tuple(str(name) for name in visible_tool_names)
    visible = set(names)
    listed = ", ".join(names) if names else "none"
    parts = [
        "You are DeltaHarness in single-lane executor mode.",
        f"Use the provided tools ({listed}) carefully.",
    ]
    guidance: list[str] = []
    if "read_zoom" in visible:
        guidance.append("Prefer read_zoom (L0/L1/L2) to inspect large source files")
    if "ripgrep" in visible:
        guidance.append("use ripgrep for broad read-only search")
    if "patch_symbol" in visible:
        guidance.append("use patch_symbol for symbol-scoped edits")
    if guidance:
        parts.append("; ".join(guidance) + ".")
    receipt_tools = [
        name for name in ("inspect_receipt", "rehydrate_ref") if name in visible
    ]
    if receipt_tools:
        parts.append(
            "Large tool outputs arrive as RCPT-XX pointers; call "
            + " or ".join(receipt_tools)
            + " when you need more detail."
        )
    if "shell" in visible:
        parts.append(
            "Shell commands and protected files require manual user confirmation."
        )
    else:
        parts.append("Protected files require manual user confirmation.")
    parts.append("Never repeat the same failing action three times.")
    return " ".join(parts)


SYSTEM_PROMPT = build_system_prompt(LOCKED_TOOL_NAMES)

_STREAM_SENSITIVE_KEY = (
    r"api[_-]?keys?|apikeys?|access[_-]?keys?|secret[_-]?keys?|"
    r"private[_-]?keys?|access[_-]?tokens?|refresh[_-]?tokens?|"
    r"client[_-]?secrets?|auth(?:orization)?s?|tokens?|secrets?|"
    r"passwords?|passwds?|pwds?|keys?|cookies?|credentials?"
)
_STREAM_OPEN_CONTEXT_RE = re.compile(
    rf"""(?ix)
    (?<![A-Za-z0-9])
    \\?["']?
    (?:{_STREAM_SENSITIVE_KEY})
    \\?["']?
    \s*
    (?:[:=]\s*)?
    \\?["']?
    $
    """
)


def _close_async_resource(resource: Any) -> None:
    """Best-effort synchronous close for an async ``aclose()`` resource."""
    aclose = getattr(resource, "aclose", None)
    if not callable(aclose):
        return
    try:
        result = aclose()
    except Exception:
        return
    if not inspect.isawaitable(result):
        return
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        try:
            asyncio.run(result)
        except Exception:
            pass
    else:
        asyncio.ensure_future(result)


@dataclass
class MeterState:
    config: Mapping[str, Any]
    guard: BudgetGuard
    active_model_id: str
    context_limit: int
    output_limit: int
    session_cost_idr: float = 0.0
    cost_unknown: bool = False
    total_input: int = 0
    total_cached: int = 0
    total_output: int = 0
    last_usage_status: str = "unknown"
    _last_usage: Any = field(default=None, repr=False)

    def pricing_for(self) -> Mapping[str, Any] | None:
        models = self.config.get("models", {}) or {}
        for role in ("executor", "planner"):
            cfg = models.get(role)
            if isinstance(cfg, Mapping) and cfg.get("id") == self.active_model_id:
                if cfg.get("price_miss_per_1m") is not None:
                    return cfg
        return None

    def estimate_cost_idr(self, usage: Any) -> float | None:
        pricing = self.pricing_for()
        if pricing is None:
            return None
        status = getattr(usage, "usage_status", "unknown")
        if status in ("unknown", "failed"):
            return None
        input_tokens = getattr(usage, "input_tokens", None)
        output_tokens = getattr(usage, "output_tokens", None)
        if input_tokens is None or output_tokens is None:
            return None
        cached = int(getattr(usage, "cached_tokens", 0) or 0)
        cache_write = int(getattr(usage, "cache_write_tokens", 0) or 0)
        t_miss = max(0, int(input_tokens) - cached - cache_write)
        price_miss = usage_mod._as_float(pricing.get("price_miss_per_1m", 0))
        price_hit = usage_mod._as_float(pricing.get("price_hit_per_1m", 0))
        price_write = usage_mod._as_float(pricing.get("price_write_per_1m", 0))
        price_out = usage_mod._as_float(pricing.get("price_out_per_1m", 0))
        if (
            price_miss is None
            or price_hit is None
            or price_write is None
            or price_out is None
        ):
            return None
        return (
            t_miss * price_miss
            + cached * price_hit
            + cache_write * price_write
            + int(output_tokens) * price_out
        ) / 1_000_000.0

    def update(self, result: Any, *, estimate_tokens: int = 0) -> None:
        usage = result.usage
        self._last_usage = usage
        status = str(getattr(usage, "usage_status", "unknown"))
        self.last_usage_status = status
        if status in ("unknown", "failed"):
            self.cost_unknown = True
        else:
            cost = self.estimate_cost_idr(usage)
            if cost is None:
                self.cost_unknown = True
            else:
                self.session_cost_idr += cost
        if status == "exact" and usage.input_tokens is not None:
            self.total_input += int(usage.input_tokens)
            self.total_cached += int(usage.cached_tokens or 0)
            self.total_output += int(usage.output_tokens or 0)
        self.guard.add_usage(usage, estimate_tokens=estimate_tokens)

    def lines(self, usage: Any | None = None) -> list[str]:
        if usage is None:
            usage = self._last_usage
        input_tokens = getattr(usage, "input_tokens", None) if usage is not None else None
        cached = getattr(usage, "cached_tokens", None) if usage is not None else None
        output_tokens = getattr(usage, "output_tokens", None) if usage is not None else None
        if input_tokens is None:
            context_line = f"Konteks: tidak diketahui / {self.context_limit} token"
        else:
            context_line = f"Konteks: {int(input_tokens)} / {self.context_limit} token"
        if input_tokens and cached is not None:
            ratio = f"{100.0 * int(cached) / int(input_tokens):.1f}%"
        else:
            ratio = "tidak diketahui"
        budget_value = self.guard.task_budget_used
        budget_text = (
            f"{int(budget_value)}"
            if float(budget_value).is_integer()
            else f"{budget_value:.2f}"
        )
        lines = [
            context_line,
            f"Cache hit: {ratio}",
            f"Turn: {self.guard.turns_used} / {self.guard.max_turns_per_task}",
            f"Budget tugas: {budget_text} / {self.guard.max_tokens_per_task} token",
        ]
        if output_tokens is not None:
            lines.append(
                f"Output: {int(output_tokens)} token | status: {self.last_usage_status}"
            )
        else:
            lines.append(f"Output: tidak diketahui | status: {self.last_usage_status}")
        if self.cost_unknown:
            lines.append("Biaya sesi (estimasi): tidak diketahui")
        else:
            models_cfg = self.config.get("models", {}) or {}
            currency = (
                (models_cfg.get("executor") or {}).get("currency", "IDR")
                if isinstance(models_cfg.get("executor"), Mapping)
                else "IDR"
            )
            prefix = "Rp" if currency == "IDR" else str(currency)
            lines.append(
                f"Biaya sesi (estimasi, {currency}): {prefix} {self.session_cost_idr:,.2f}"
            )
        return lines

    def render(self, console: Console, usage: Any | None = None) -> None:
        if usage is not None:
            self._last_usage = usage
        body = "\n".join(self.lines(usage))
        console.print(Panel(body, title="Meter Token", expand=False))


def estimate_messages_tokens(messages: list[dict[str, Any]]) -> int:
    """Compatibility wrapper around the canonical capsule estimator."""
    return capsule.estimate_messages_tokens(messages)


def tool_error_json(
    code: str, message: str, *, tool: str | None = None
) -> str:
    payload: dict[str, Any] = {"ok": False, "error": code, "message": message}
    if tool:
        payload["tool"] = tool
    return json.dumps(payload, ensure_ascii=False, sort_keys=True)


def non_interactive_confirm(prompt: str) -> bool:
    """Show the full confirmation request but always deny without a human."""
    try:
        print(prompt, flush=True)
    except OSError:
        pass
    return False


def denied_tool_names(config: Mapping[str, Any]) -> set[str]:
    """Return tools denied via ``runtime.denied_tools`` config."""
    runtime_cfg = config.get("runtime", {}) if isinstance(config, Mapping) else {}
    raw = (
        runtime_cfg.get("denied_tools", ())
        if isinstance(runtime_cfg, Mapping)
        else ()
    )
    if isinstance(raw, (list, tuple, set)):
        return {str(item) for item in raw}
    return set()


def _arg_str(
    arguments: Mapping[str, Any], key: str, *, required: bool = True
) -> str | None:
    value = arguments.get(key)
    if value is None:
        if required:
            raise ToolError(f"missing required argument: {key}", code="invalid_arguments")
        return None
    if not isinstance(value, str):
        raise ToolError(
            f"argument {key!r} must be a string", code="invalid_arguments"
        )
    if required and not value:
        raise ToolError(
            f"argument {key!r} must not be empty", code="invalid_arguments"
        )
    return value


def _arg_int(
    arguments: Mapping[str, Any],
    key: str,
    *,
    default: int | None = None,
    minimum: int = 1,
) -> int | None:
    value = arguments.get(key, default)
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int):
        raise ToolError(
            f"argument {key!r} must be an integer", code="invalid_arguments"
        )
    if value < minimum:
        raise ToolError(
            f"argument {key!r} must be >= {minimum}", code="invalid_arguments"
        )
    return value


def execute_tool_call(
    name: str,
    arguments: Mapping[str, Any],
    *,
    path_guard: PathGuard,
    vault: LocalTokenVault,
    conn: sqlite3.Connection,
    session_id: str,
    config: Mapping[str, Any],
    workspace: str | os.PathLike[str],
    confirm_fn: Callable[[str], bool] | None,
    epoch_number: int = 1,
    lane: str = "executor",
) -> str:
    """Dispatch one locked tool call; raises ToolError on failure."""
    if name not in LOCKED_TOOL_NAMES:
        raise ToolError(f"unknown or unlocked tool: {name}", code="unknown_tool")
    if name in denied_tool_names(config):
        raise ToolError(
            f"tool {name!r} is denied by configuration", code="tool_denied"
        )
    if name == "read_file":
        path = _arg_str(arguments, "path")
        assert path is not None
        start_line = _arg_int(arguments, "start_line")
        end_line = _arg_int(arguments, "end_line")
        return read_file(
            path,
            start_line,
            end_line,
            guard=path_guard,
            vault=vault,
            conn=conn,
            session_id=session_id,
            config=config,
            workspace=workspace,
            epoch_number=epoch_number,
            lane=lane,
        )
    if name == "write_file":
        path = _arg_str(arguments, "path")
        content = _arg_str(arguments, "content", required=False)
        if content is None:
            if "content" not in arguments or arguments.get("content") is None:
                raise ToolError(
                    "missing required argument: content", code="invalid_arguments"
                )
        return write_file(
            path or "",
            content or "",
            guard=path_guard,
            vault=vault,
            config=config,
            workspace=workspace,
            confirm_fn=confirm_fn,
            conn=conn,
            session_id=session_id,
            epoch_number=epoch_number,
            lane=lane,
        )
    if name == "replace_text":
        path = _arg_str(arguments, "path")
        old_text = _arg_str(arguments, "old_text", required=False)
        new_text = _arg_str(arguments, "new_text", required=False)
        if old_text is None or new_text is None:
            raise ToolError(
                "replace_text requires old_text and new_text strings",
                code="invalid_arguments",
            )
        return replace_text(
            path or "",
            old_text,
            new_text,
            guard=path_guard,
            vault=vault,
            config=config,
            workspace=workspace,
            confirm_fn=confirm_fn,
            conn=conn,
            session_id=session_id,
            epoch_number=epoch_number,
            lane=lane,
        )
    if name == "shell":
        command = _arg_str(arguments, "command")
        assert command is not None
        timeout_sec = _arg_int(arguments, "timeout_sec", default=60) or 60
        return shell(
            command,
            timeout_sec,
            vault=vault,
            conn=conn,
            session_id=session_id,
            config=config,
            workspace=workspace,
            confirm_fn=confirm_fn,
            epoch_number=epoch_number,
            lane=lane,
        )
    if name == "inspect_receipt":
        receipt_id = _arg_str(arguments, "receipt_id")
        assert receipt_id is not None
        grep = _arg_str(arguments, "grep", required=False) or None
        lines = _arg_int(arguments, "lines", default=30) or 30
        try:
            return str(
                inspect_receipt(
                    conn,
                    receipt_id,
                    vault=vault,
                    grep=grep,
                    lines=lines,
                    session_id=session_id,
                    config=config,
                )
            )
        except ReceiptNotFound as exc:
            raise ToolError(str(exc), code="receipt_not_found") from exc
    if name == "rehydrate_ref":
        file_id = _arg_str(arguments, "file_id")
        line_range = _arg_str(arguments, "line_range", required=False)
        try:
            return str(
                rehydrate_ref(
                    conn,
                    file_id or "",
                    line_range,
                    vault=vault,
                    session_id=session_id,
                    lane=lane,
                    config=config,
                )
            )
        except FileRefNotFound as exc:
            raise ToolError(str(exc), code="file_ref_not_found") from exc
        except ValueError as exc:
            raise ToolError(str(exc), code="invalid_range") from exc
    if name == "read_zoom":
        path = _arg_str(arguments, "path")
        assert path is not None
        raw_level = arguments.get("level", "L0")
        if isinstance(raw_level, bool) or not isinstance(raw_level, (str, int)):
            raise ToolError(
                "argument 'level' must be one of L0, L1, L2, L3",
                code="invalid_arguments",
            )
        symbol = _arg_str(arguments, "symbol", required=False)
        return read_zoom(
            path,
            raw_level,
            symbol,
            guard=path_guard,
            vault=vault,
            conn=conn,
            session_id=session_id,
            config=config,
            workspace=workspace,
            epoch_number=epoch_number,
            lane=lane,
        )
    if name == "patch_symbol":
        path = _arg_str(arguments, "path")
        symbol_name = _arg_str(arguments, "symbol_name")
        new_code_or_diff = _arg_str(arguments, "new_code_or_diff")
        assert path is not None
        assert symbol_name is not None
        assert new_code_or_diff is not None
        return patch_symbol(
            path,
            symbol_name,
            new_code_or_diff,
            guard=path_guard,
            vault=vault,
            config=config,
            workspace=workspace,
            confirm_fn=confirm_fn,
            conn=conn,
            session_id=session_id,
            epoch_number=epoch_number,
            lane=lane,
        )
    if name == "ripgrep":
        pattern = _arg_str(arguments, "pattern")
        assert pattern is not None
        path = _arg_str(arguments, "path", required=False) or "."
        glob_filter = _arg_str(arguments, "glob", required=False)
        raw_case = arguments.get("case_sensitive", True)
        if not isinstance(raw_case, bool):
            raise ToolError(
                "argument 'case_sensitive' must be a boolean",
                code="invalid_arguments",
            )
        max_results = _arg_int(arguments, "max_results", default=500) or 500
        if max_results > 5000:
            raise ToolError(
                "argument 'max_results' must be <= 5000",
                code="invalid_arguments",
            )
        return ripgrep(
            pattern,
            path,
            glob=glob_filter,
            case_sensitive=raw_case,
            max_results=max_results,
            guard=path_guard,
            vault=vault,
            conn=conn,
            session_id=session_id,
            config=config,
            workspace=workspace,
            epoch_number=epoch_number,
            lane=lane,
        )
    raise ToolError(f"unknown or unlocked tool: {name}", code="unknown_tool")


class HarnessSession:
    """Single-lane executor session with locked tools, ledger and meter."""

    def __init__(
        self,
        *,
        config: Mapping[str, Any],
        config_path: Path | None = None,
        workspace: str | os.PathLike[str] | None = None,
        model_override: str | None = None,
        client: Any | None = None,
        vault: LocalTokenVault | None = None,
        console: Console | None = None,
        confirm_fn: Callable[[str], bool] | None = None,
        interactive: bool = True,
        session_id: str | None = None,
        ledger_path: str | os.PathLike[str] | None = None,
        usage_db_path: str | os.PathLike[str] | None = None,
        project_hash: str = "project",
        stream: bool = True,
    ) -> None:
        self.config = config
        self.config_path = Path(config_path).resolve() if config_path else None
        if workspace is not None:
            self.workspace = Path(workspace).resolve()
        elif self.config_path is not None:
            self.workspace = self.config_path.parent
        else:
            self.workspace = Path.cwd()
        self.model_override = model_override
        self.interactive = interactive
        self.stream = bool(stream)
        self.stream_prefix = ""
        self.last_response_streamed = False
        self.last_turn_failed = False
        self._streamed_parts: list[str] = []
        self._stream_pending = ""
        self._stream_prefix_printed = False
        self.console = console or Console()
        if confirm_fn is not None:
            self.confirm_fn: Callable[[str], bool] | None = confirm_fn
        elif interactive:
            self.confirm_fn = None  # tools use default_confirm (manual stdin)
        else:
            self.confirm_fn = non_interactive_confirm
        self.vault = (
            vault
            if vault is not None
            else LocalTokenVault(repo_root=self.workspace)
        )
        self.session_id = session_id or f"S-{uuid.uuid4().hex[:12]}"
        self.project_hash = project_hash
        self.lane = "executor"

        models_cfg = self.config.get("models", {}) or {}
        role = str(models_cfg.get("default_single_lane_role", "executor") or "executor")
        if role not in ("executor", "planner"):
            role = "executor"
        self.active_role = role
        self.binding = resolve_model_binding(
            self.config, self.active_role, model_override=model_override
        )
        self.active_model_id = self.binding.model_id

        ledger_cfg = self.config.get("ledger", {}) or {}
        self.safety_margin_tokens = int(
            ledger_cfg.get("safety_margin_tokens", epoch.SAFETY_MARGIN_TOKENS)
        )
        raw_ledger: Any = (
            ledger_path
            if ledger_path is not None
            else ledger_cfg.get("db_path", ".delta_harness/ledger.db")
        )
        self.ledger_path = Path(raw_ledger)
        if not self.ledger_path.is_absolute():
            self.ledger_path = self.workspace / self.ledger_path

        runtime_cfg = self.config.get("runtime", {}) or {}
        raw_usage: Any = (
            usage_db_path
            if usage_db_path is not None
            else runtime_cfg.get("global_usage_db")
        )
        self.usage_db_path: Path | None = None
        if raw_usage:
            self.usage_db_path = Path(raw_usage)
            if not self.usage_db_path.is_absolute():
                self.usage_db_path = self.workspace / self.usage_db_path

        db.init_ledger_db(self.ledger_path)
        self.conn = db.connect(self.ledger_path)
        self._owns_client = False
        self.client: Any = None
        self._closed = False
        try:
            if self.usage_db_path is not None:
                db.init_global_usage_db(self.usage_db_path)

            all_schemas = tool_schemas()
            locked = set(LOCKED_TOOL_NAMES)
            locked_schemas = [
                schema
                for schema in all_schemas
                if schema.get("function", {}).get("name") in locked
            ]
            names = tuple(
                str(schema["function"]["name"]) for schema in locked_schemas
            )
            if names != LOCKED_TOOL_NAMES:
                raise RuntimeError("locked toolset mismatch")
            self.locked_tool_names = names
            denied = denied_tool_names(self.config)
            self.tool_schemas = [
                schema
                for schema in locked_schemas
                if str(schema["function"]["name"]) not in denied
            ]
            visible_names = tuple(
                str(schema["function"]["name"]) for schema in self.tool_schemas
            )
            self.system_prompt = build_system_prompt(visible_names)
            self.toolset_digest = self.vault.internal_hash(
                json.dumps(list(visible_names), sort_keys=True)
            )
            self.pinned_prefix_hash = capsule.Capsule.compute_pinned_prefix_hash(
                __version__,
                self.active_model_id,
                self.system_prompt,
                self.toolset_digest,
            )
            resumed = db.resume_session(self.conn, self.session_id)
            if resumed is not None:
                stored_hash = str(
                    resumed.session.get("pinned_prefix_hash") or ""
                )
                if stored_hash != self.pinned_prefix_hash:
                    raise RuntimeError(
                        f"pinned prefix mismatch for session {self.session_id}: "
                        "model, system prompt, toolset, or version changed"
                    )
                self.conn.execute(
                    "UPDATE sessions SET status = 'active', "
                    "updated_at = strftime('%Y-%m-%dT%H:%M:%fZ','now') "
                    "WHERE session_id = ?",
                    (self.session_id,),
                )
                self.conn.commit()
            else:
                db.insert_session(
                    self.conn,
                    session_id=self.session_id,
                    pinned_prefix_hash=self.pinned_prefix_hash,
                    active_mode="coding",
                    status="active",
                )
                self.conn.commit()
            # Never reuse a [SEC_XX] placeholder that already exists anywhere in
            # the ledger SQLite (including other sessions in the same DB).
            self.vault.seed_from_ledger(self.conn)

            self.path_guard = PathGuard(self.workspace, config=self.config)
            self.jit_store = jit_rules.JitRuleStore.from_workspace(
                self.workspace, self.config
            )
            self.repo_map_l0 = repo_map.build_repo_map_l0(
                self.workspace, config=self.config, vault=self.vault
            )
            checkpoint_segment = jit_rules.load_checkpoint_segment(
                self.workspace, self.config
            )
            rendered_checkpoint = checkpoint_segment.render()
            checkpoint_handoff: ScrubbedText | None = None
            if rendered_checkpoint.strip():
                checkpoint_origin = self.workspace / checkpoint_segment.source
                checkpoint_handoff = self.vault.scrub(
                    jit_rules.CHECKPOINT_SNAPSHOT_MARKER + rendered_checkpoint,
                    origin_path=checkpoint_origin,
                )
            has_init_snapshot = (
                self.conn.execute(
                    "SELECT 1 FROM epoch_snapshots "
                    "WHERE session_id = ? AND lane = ? AND epoch_number = 1",
                    (self.session_id, self.lane),
                ).fetchone()
                is not None
            )
            if (
                self.repo_map_l0.strip() or checkpoint_handoff is not None
            ) and not has_init_snapshot:
                db.insert_epoch_snapshot(
                    self.conn,
                    session_id=self.session_id,
                    lane=self.lane,
                    epoch_number=1,
                    mode_at_epoch="coding",
                    pinned_prefix_hash=self.pinned_prefix_hash,
                    repo_map_l0=(
                        self.vault.scrub(self.repo_map_l0)
                        if self.repo_map_l0.strip()
                        else None
                    ),
                    handoff_summary=checkpoint_handoff,
                    flush_reason="init",
                )
                self.conn.commit()
            self.guard = BudgetGuard(
                self.config, usage_db_path=self.usage_db_path
            )
            self.meter = MeterState(
                config=self.config,
                guard=self.guard,
                active_model_id=self.active_model_id,
                context_limit=self.binding.context_limit,
                output_limit=self.binding.output_limit,
            )
            self._owns_client = client is None
            self.client = (
                client
                if client is not None
                else NineRouterClient(
                    self.config,
                    usage_db_path=self.usage_db_path,
                    vault=self.vault,
                    session_id=self.session_id,
                    project_hash=self.project_hash,
                )
            )
            if hasattr(self.client, "on_attempt_event"):
                self.client.on_attempt_event = self._on_router_attempt
            if resumed is not None:
                restored = capsule.reconstruct_capsule_on_restart(
                    self.conn,
                    self.session_id,
                    self.lane,
                    self.vault,
                    __version__,
                    self.active_model_id,
                    self.system_prompt,
                    self.toolset_digest,
                    context_limit=self.binding.context_limit,
                    output_limit=self.binding.output_limit,
                    safety_margin_tokens=self.safety_margin_tokens,
                )
                self.messages = restored.to_messages()
                self._turn_counter = max(
                    (
                        int(row.get("turn_index") or 0)
                        for row in resumed.transcript
                    ),
                    default=0,
                )
                self.total_turns = int(
                    resumed.session.get("total_turns") or 0
                )
            else:
                self.messages = [
                    {
                        "role": "system",
                        "content": self.vault.scrub(self.system_prompt).text,
                    }
                ]
                self._turn_counter = 0
                self.total_turns = 0
            self.task_id: str | None = None
            self._tool_categories: dict[str, str] = {}
            self.pre_send_estimator = awareness.PreSendEstimator()
            self.cache_alarm = awareness.CacheBreakAlarm()
            self.task_summary = awareness.TaskTokenSummary()
            self._pending_tier0_saved_tokens_est = 0
            self._pending_rehydration_count = 0
        except BaseException:
            try:
                self.conn.close()
            except Exception:
                pass
            if self._owns_client and self.client is not None:
                _close_async_resource(self.client)
            raise

    @staticmethod
    def _stream_safe_cut(text: str) -> int:
        candidate = 0
        quote: str | None = None
        escaped = False
        for index, ch in enumerate(text):
            if escaped:
                escaped = False
                continue
            if ch == "\\":
                escaped = True
                continue
            if quote is not None:
                if ch == quote:
                    quote = None
                continue
            if ch in "\"'" and (index == 0 or not text[index - 1].isalnum()):
                quote = ch
                continue
            if ch.isspace():
                candidate = index + 1
        if candidate <= 0:
            return 0
        prefix = text[:candidate]
        match = _STREAM_OPEN_CONTEXT_RE.search(prefix)
        if match is not None:
            candidate = match.start()
        return candidate

    def _emit_stream_text(self, text: str) -> None:
        scrubbed = self.vault.scrub(text).text
        if not scrubbed:
            return
        if self.stream_prefix and not self._stream_prefix_printed:
            self.console.print(
                self.stream_prefix,
                end="",
                markup=False,
                highlight=False,
                soft_wrap=True,
            )
            self._stream_prefix_printed = True
        self._streamed_parts.append(scrubbed)
        self.console.print(
            scrubbed,
            end="",
            markup=False,
            highlight=False,
            soft_wrap=True,
        )
        try:
            stream_file = getattr(self.console, "file", None)
            if stream_file is not None and hasattr(stream_file, "flush"):
                stream_file.flush()
        except (OSError, ValueError):
            pass

    def _drain_stream_pending(self, *, force: bool = False) -> None:
        if not self._stream_pending:
            return
        if force:
            cut = len(self._stream_pending)
        else:
            cut = self._stream_safe_cut(self._stream_pending)
        if cut <= 0:
            return
        chunk = self._stream_pending[:cut]
        self._stream_pending = self._stream_pending[cut:]
        self._emit_stream_text(chunk)

    def _on_router_attempt(self, event: Any) -> None:
        """Print one line for every retry/fallback attempt decision."""
        self._drain_stream_pending(force=True)
        had_partial = bool(self._streamed_parts)
        if had_partial:
            self.console.print(
                " [dibatalkan]",
                end="",
                markup=False,
                highlight=False,
                soft_wrap=True,
            )
            self.console.print("", markup=False, highlight=False)
        self._streamed_parts.clear()
        self._stream_pending = ""
        self._stream_prefix_printed = False
        kind = str(getattr(event, "kind", "retry") or "retry").lower()
        label = "fallback" if kind == "fallback" else "retry"
        attempt = getattr(event, "attempt", "?")
        model_id = str(getattr(event, "model_id", "") or "")
        failed_model_id = str(getattr(event, "failed_model_id", "") or "")
        if failed_model_id and failed_model_id != model_id:
            model_text = f"{model_id} (gagal: {failed_model_id})"
        else:
            model_text = model_id
        reason = " ".join(str(getattr(event, "reason", "") or "").split())
        line = (
            f"Router {label} percobaan ke-{attempt} | "
            f"model: {model_text} | alasan: {reason}"
        )
        self.console.print(
            self.vault.scrub(line).text,
            markup=False,
            highlight=False,
            soft_wrap=True,
        )

    # --- Transcript / task helpers ----------------------------------------

    def _current_epoch(self) -> int:
        return epoch.get_current_epoch(self.conn, self.session_id, self.lane)

    def _record(
        self,
        *,
        role: str,
        content: ScrubbedText,
        tool_calls_json: ScrubbedText | None = None,
        tool_call_id: str | None = None,
        task_id: str | None = None,
        token_estimate: int = 0,
    ) -> int:
        self._turn_counter += 1
        db.insert_execution_transcript(
            self.conn,
            session_id=self.session_id,
            epoch_number=self._current_epoch(),
            turn_index=self._turn_counter,
            role=role,
            content_scrubbed=content,
            lane=self.lane,
            agent_role=self.lane,
            included_in_window=1,
            token_estimate=token_estimate,
            tool_calls_json_scrubbed=tool_calls_json,
            tool_call_id=tool_call_id,
            task_id=task_id if task_id is not None else self.task_id,
        )
        self.conn.commit()
        return self._turn_counter

    def _create_task(self, user_message: str) -> str:
        scrubbed_user = self.vault.scrub(user_message)
        task_id = f"T-{uuid.uuid4().hex[:12]}"
        db.insert_task(
            self.conn, task_id=task_id, session_id=self.session_id, status="active"
        )
        self.conn.commit()
        self.task_id = task_id
        self.guard.reset_task(task_id)
        self.task_summary.reset()
        self.messages.append({"role": "user", "content": scrubbed_user.text})
        self._record(
            role="user",
            content=scrubbed_user,
            task_id=task_id,
            token_estimate=max(1, len(scrubbed_user.text) // 4),
        )
        return task_id

    def _finish_task(self, status: str) -> None:
        if self.task_id is None:
            return
        self.conn.execute(
            "UPDATE tasks SET status = ?, budget_used = ? WHERE task_id = ?",
            (status, int(round(self.guard.task_budget_used)), self.task_id),
        )
        self.conn.commit()

    # --- Usage report / context awareness (FR-14, FR-16) -------------------

    def usage_report(
        self, days: int = 1, *, today: date | str | None = None
    ) -> usage_mod.UsageReport:
        """Build a usage report from the configured global telemetry DB."""
        if self.usage_db_path is None:
            raise ValueError("Global usage DB tidak dikonfigurasi")
        if not self.usage_db_path.is_file():
            raise FileNotFoundError(
                f"Global usage DB tidak ditemukan: {self.usage_db_path}"
            )
        conn = db.connect(self.usage_db_path)
        try:
            return usage_mod.build_usage_report(
                conn, days=days, today=today, config=self.config
            )
        finally:
            conn.close()

    def render_usage(self, days: int = 1) -> str:
        """Return a vault-scrubbed usage report for the interactive TUI."""
        report = self.usage_report(days)
        return usage_mod.format_usage_report(report, vault=self.vault)

    def print_usage(self, days: int = 1) -> None:
        try:
            text = self.render_usage(days)
        except (ValueError, FileNotFoundError) as exc:
            text = f"Usage: {exc}"
        self.console.print(
            self.vault.scrub(text).text,
            markup=False,
            highlight=False,
            soft_wrap=True,
        )

    # --- /context breakdown (FR-16) ---------------------------------------

    def _breakdown_for(
        self, capsule_obj: capsule.Capsule
    ) -> awareness.ContextBreakdown:
        return awareness.build_context_breakdown(
            capsule_obj,
            system_prompt=self.vault.scrub(self.system_prompt).text,
            tool_schemas=self.tool_schemas,
            tool_categories=self._tool_categories,
            context_limit=self.binding.context_limit,
        )

    def context_breakdown(self) -> awareness.ContextBreakdown:
        """Estimate the next request's tokens per context section."""
        capsule_obj = epoch.assemble_capsule(
            self.conn,
            self.session_id,
            self.lane,
            self._current_epoch(),
            self.vault,
            self.system_prompt,
            self.active_model_id,
            self.toolset_digest,
            self.binding.context_limit,
            self.binding.output_limit,
            safety_margin=self.safety_margin_tokens,
        )
        return self._breakdown_for(capsule_obj)

    def render_context(self) -> str:
        return self.context_breakdown().render()

    def print_context(self) -> None:
        self.console.print(
            self.vault.scrub(self.render_context()).text,
            markup=False,
            highlight=False,
            soft_wrap=True,
        )

    def print_task_summary(self) -> None:
        if self.task_summary.requests == 0:
            return
        self.console.print(
            self.vault.scrub(self.task_summary.render()).text,
            markup=False,
            highlight=False,
            soft_wrap=True,
        )

    def _emit_budget_warnings(self) -> None:
        for warning in self.guard.check_budget_warnings():
            self.console.print(
                self.vault.scrub(warning).text,
                markup=False,
                highlight=False,
                soft_wrap=True,
            )

    def _check_cache_break(self, usage: Any) -> None:
        alarm = self.cache_alarm.record(
            input_tokens=getattr(usage, "input_tokens", None),
            cached_tokens=getattr(usage, "cached_tokens", None),
            prefix_hash=self.pinned_prefix_hash,
        )
        if alarm is not None:
            self.console.print(
                self.vault.scrub(alarm).text,
                markup=False,
                highlight=False,
                soft_wrap=True,
            )

    # --- JIT rules / checkpoint helpers ------------------------------------

    @staticmethod
    def _jit_card_id(content: str) -> str | None:
        first_line = content.splitlines()[0] if content else ""
        match = re.match(r"^\[JIT RULE (\S+)", first_line)
        return match.group(1) if match else None

    def _active_jit_card_ids(self) -> set[str]:
        rows = self.conn.execute(
            "SELECT content_scrubbed FROM execution_transcript "
            "WHERE session_id = ? AND lane = ? AND epoch_number = ? "
            "AND role = 'system_jit' AND included_in_window = 1 "
            "ORDER BY turn_index ASC, turn_id ASC",
            (self.session_id, self.lane, self._current_epoch()),
        ).fetchall()
        active: set[str] = set()
        for row in rows:
            card_id = self._jit_card_id(str(row[0] or ""))
            if card_id is not None:
                active.add(card_id)
        return active

    def _jit_trigger_text(self) -> str:
        rows = self.conn.execute(
            "SELECT role, content_scrubbed, tool_calls_json_scrubbed "
            "FROM execution_transcript "
            "WHERE session_id = ? AND lane = ? AND included_in_window = 1 "
            "AND role <> 'system_jit' "
            "ORDER BY turn_index DESC, turn_id DESC LIMIT 12",
            (self.session_id, self.lane),
        ).fetchall()
        chunks: list[str] = []
        for row in reversed(rows):
            role = str(row[0])
            content = str(row[1] or "")
            calls = str(row[2] or "")
            if content:
                chunks.append(content[:4000])
            if role == "assistant" and calls:
                chunks.append(calls[:4000])
        text = "\n".join(chunks)
        if len(text) > 24_000:
            text = text[-24_000:]
        return text

    def _ensure_jit_rules(self) -> None:
        limit = max(0, int(self.jit_store.top_k))
        if limit <= 0 or not self.jit_store.cards:
            return
        active = self._active_jit_card_ids()
        remaining = limit - len(active)
        if remaining <= 0:
            return
        trigger = self._jit_trigger_text()
        if not trigger.strip():
            return
        selected = self.jit_store.select(
            trigger, top_k=remaining, exclude_ids=active
        )
        for card in selected:
            scrubbed = self.vault.scrub(
                card.render(), origin_path=self.workspace / card.source
            )
            self._record(
                role="system_jit",
                content=scrubbed,
                token_estimate=max(1, len(scrubbed.text) // 4),
            )


# --- Task loop ---------------------------------------------------------

    @staticmethod
    def _tool_result_error(name: str, text: str) -> str | None:
        if name == "shell":
            match = re.search(r"\|\s*exit:\s*(-?\d+)", text)
            if match and int(match.group(1)) != 0:
                lines = [line.strip() for line in text.splitlines() if line.strip()]
                header = re.sub(
                    r"^\[RCPT-\d+\]\s*", "", lines[0] if lines else text.strip()
                )
                details = [
                    line
                    for line in lines[1:]
                    if line.lower().startswith(("summary:", "top_err:"))
                ]
                signature = " | ".join(part for part in [header, *details] if part)
                return normalize_error(signature)
        return None

    def _process_tool_calls(self, tool_calls: list[dict[str, Any]]) -> None:
        current_epoch = self._current_epoch()
        with collect_precompile_metrics() as precompile_metrics:
            for call in tool_calls:
                call_id = str(call["id"])
                function = call["function"]
                name = str(function.get("name") or "")
                self._tool_categories[call_id] = awareness.classify_tool(name)
                arguments_raw = function.get("arguments")
                error: str | None = None
                tool_succeeded = False
                try:
                    if isinstance(arguments_raw, Mapping):
                        arguments = dict(arguments_raw)
                    elif arguments_raw is None or (
                        isinstance(arguments_raw, str) and not arguments_raw.strip()
                    ):
                        arguments = {}
                    elif isinstance(arguments_raw, str):
                        parsed = json.loads(arguments_raw)
                        if not isinstance(parsed, Mapping):
                            raise ValueError("arguments must be a JSON object")
                        arguments = dict(parsed)
                    else:
                        raise ValueError("arguments must be a JSON string")
                except (ValueError, TypeError) as exc:
                    text = tool_error_json(
                        "invalid_json",
                        f"invalid tool arguments: {exc}",
                        tool=name or None,
                    )
                    error = normalize_error(f"invalid_json:{name}:{exc}")
                else:
                    try:
                        result = execute_tool_call(
                            name,
                            arguments,
                            path_guard=self.path_guard,
                            vault=self.vault,
                            conn=self.conn,
                            session_id=self.session_id,
                            config=self.config,
                            workspace=self.workspace,
                            confirm_fn=self.confirm_fn,
                            epoch_number=current_epoch,
                            lane=self.lane,
                        )
                        text = self.vault.scrub(str(result)).text
                        tool_succeeded = True
                    except ToolError as exc:
                        text = tool_error_json(exc.code, exc.message, tool=name or None)
                        error = normalize_error(f"{name}:{exc.code}:{exc.message}")
                    except Exception as exc:  # never crash the loop on tool bugs
                        text = tool_error_json(
                            "internal_error", str(exc), tool=name or None
                        )
                        error = normalize_error(f"{name}:internal_error:{exc}")
                if tool_succeeded and name == "rehydrate_ref":
                    self._pending_rehydration_count += 1
                result_scrubbed = self.vault.scrub(text)
                self.messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": call_id,
                        "name": name,
                        "content": result_scrubbed.text,
                    }
                )
                self._record(
                    role="tool",
                    content=result_scrubbed,
                    tool_call_id=call_id,
                    token_estimate=max(1, len(result_scrubbed.text) // 4),
                )
                if error is None:
                    error = self._tool_result_error(name, result_scrubbed.text)
                if error is not None:
                    self.guard.check_error(error)
        self._pending_tier0_saved_tokens_est += int(
            precompile_metrics.get("tier0_saved_tokens_est", 0)
        )

    async def _task_loop(self) -> str:
        while True:
            current_epoch = self._current_epoch()
            flush_result = epoch.maybe_flush_epoch(
                self.conn,
                self.session_id,
                self.lane,
                current_epoch,
                self.vault,
                self.system_prompt,
                self.active_model_id,
                self.toolset_digest,
                self.binding.context_limit,
                self.binding.output_limit,
                safety_margin=self.safety_margin_tokens,
                repo_map_l0=lambda: repo_map.build_repo_map_l0(
                    self.workspace, config=self.config, vault=self.vault
                ),
            )
            if flush_result.status == "error":
                raise GuardViolation(
                    f"epoch flush failed: {flush_result.message}",
                    reason="epoch_flush_error",
                )
            if flush_result.status == "over_cap":
                total = (
                    flush_result.capsule.total_tokens
                    if flush_result.capsule is not None
                    else None
                )
                threshold = (
                    self.binding.context_limit
                    - self.binding.output_limit
                    - self.safety_margin_tokens
                )
                raise GuardViolation(
                    f"context fence after epoch flush: {flush_result.message}",
                    reason="context_fence",
                    limit=threshold,
                    current=total,
                )
            active_capsule = flush_result.capsule
            if active_capsule is None:  # pragma: no cover - defensive
                raise GuardViolation(
                    f"epoch capsule unavailable: {flush_result.message}",
                    reason="epoch_error",
                )
            flush_reason: str | None = None
            esgl_saved_tokens_est = 0
            if flush_result.status == "ok":
                if flush_result.epoch_number is not None:
                    current_epoch = flush_result.epoch_number
                flush_reason = "context_limit"
                esgl_saved_tokens_est = flush_result.esgl_saved_tokens_est

            # The Turn-1 checkpoint lives in Block 2 (init epoch snapshot) and
            # is dropped from the frozen layer after the first epoch flush.
            # JIT rule cards are appended to Block 3 and retained until flush.
            self._ensure_jit_rules()
            active_capsule = epoch.assemble_capsule(
                self.conn,
                self.session_id,
                self.lane,
                current_epoch,
                self.vault,
                self.system_prompt,
                self.active_model_id,
                self.toolset_digest,
                self.binding.context_limit,
                self.binding.output_limit,
                safety_margin=self.safety_margin_tokens,
            )

            capsule_messages = active_capsule.to_messages()
            capsule_estimated = capsule.estimate_messages_tokens(capsule_messages)
            request_breakdown = self._breakdown_for(active_capsule)
            request_estimated = request_breakdown.total
            self.guard.before_request(
                estimated_tokens=capsule_estimated,
                context_limit=self.binding.context_limit,
                output_limit=self.binding.output_limit,
            )
            self.guard.start_turn()
            self.total_turns += 1
            pre_send_warning = self.pre_send_estimator.check(request_estimated)
            if pre_send_warning is not None:
                self.console.print(
                    pre_send_warning, markup=False, highlight=False, soft_wrap=True
                )
            chat_kwargs: dict[str, Any] = {
                "messages": [dict(message) for message in capsule_messages],
                "role": self.active_role,
                "tools": self.tool_schemas,
                "session_id": self.session_id,
                "project_hash": self.project_hash,
                "task_id": self.task_id,
                "lane": self.lane,
                "epoch_number": current_epoch,
                "flush_reason": flush_reason,
                "tier0_saved_tokens_est": self._pending_tier0_saved_tokens_est,
                "esgl_saved_tokens_est": esgl_saved_tokens_est,
                "rehydration_count": self._pending_rehydration_count,
            }
            if self.model_override:
                chat_kwargs["model"] = self.model_override
            self._streamed_parts = []
            self._stream_pending = ""
            self._stream_prefix_printed = False

            def on_delta(piece: str) -> None:
                text = str(piece or "")
                if not text:
                    return
                self._stream_pending += text
                self._drain_stream_pending()

            if self.stream:
                chat_kwargs["stream"] = True
                chat_kwargs["on_delta"] = on_delta
            elif "stream" not in chat_kwargs:
                chat_kwargs["stream"] = False
            self._pending_tier0_saved_tokens_est = 0
            self._pending_rehydration_count = 0
            try:
                result = await self.client.chat(**chat_kwargs)
            except RouterError as exc:
                self._drain_stream_pending(force=True)
                self.guard.check_error(f"9router transport error: {exc}")
                raise
            self._drain_stream_pending(force=True)
            if self._streamed_parts:
                self.console.print("", markup=False, highlight=False)
            try:
                self.meter.update(result, estimate_tokens=capsule_estimated)
            except GuardViolation:
                self.meter.render(self.console, getattr(result, "usage", None))
                raise
            self.meter.render(self.console, getattr(result, "usage", None))
            self.guard.check_daily()
            self._emit_budget_warnings()
            self._check_cache_break(getattr(result, "usage", None))
            self.task_summary.add_request(
                request_breakdown,
                output_tokens=getattr(getattr(result, "usage", None), "output_tokens", None),
            )

            raw_content = getattr(result, "content", "") or ""
            content_scrubbed = self.vault.scrub(str(raw_content))
            raw_tool_calls = getattr(result, "tool_calls", None) or None
            if not raw_tool_calls:
                self.last_response_streamed = bool(
                    self._streamed_parts
                    and "".join(self._streamed_parts) == content_scrubbed.text
                )
                self.messages.append(
                    {"role": "assistant", "content": content_scrubbed.text}
                )
                self._record(
                    role="assistant",
                    content=content_scrubbed,
                    token_estimate=max(1, len(content_scrubbed.text) // 4),
                )
                return content_scrubbed.text

            normalized_calls: list[dict[str, Any]] = []
            for call in raw_tool_calls:
                raw_call = call if isinstance(call, Mapping) else {}
                raw_function = raw_call.get("function")
                function = raw_function if isinstance(raw_function, Mapping) else {}
                call_id = raw_call.get("id") or f"call_{uuid.uuid4().hex[:12]}"
                name = str(function.get("name") or "")
                raw_arguments = function.get("arguments")
                if isinstance(raw_arguments, str):
                    arguments_text = raw_arguments
                else:
                    arguments_text = json.dumps(
                        raw_arguments, ensure_ascii=False, sort_keys=True
                    )
                normalized_calls.append(
                    {
                        "id": str(call_id),
                        "type": "function",
                        "function": {"name": name, "arguments": arguments_text},
                    }
                )
            calls_scrubbed = self.vault.scrub_tool_calls_json(normalized_calls)
            scrubbed_calls = json.loads(calls_scrubbed.text)
            self.messages.append(
                {
                    "role": "assistant",
                    "content": content_scrubbed.text or None,
                    "tool_calls": scrubbed_calls,
                }
            )
            self._record(
                role="assistant",
                content=content_scrubbed,
                tool_calls_json=calls_scrubbed,
                token_estimate=max(1, len(content_scrubbed.text) // 4),
            )
            self._process_tool_calls(normalized_calls)

    def process_message(self, user_message: str) -> str:
        return asyncio.run(self.handle_user_message(user_message))

    async def handle_user_message(self, user_message: str) -> str:
        if self._closed:
            raise RuntimeError("session is closed")
        if not str(user_message or "").strip():
            return ""
        self.last_turn_failed = False
        self.last_response_streamed = False
        self._create_task(user_message)
        try:
            response = await self._task_loop()
        except RepeatedErrorLoop as exc:
            self.last_turn_failed = True
            self._finish_task("paused")
            return (
                f"Loop Guard: {exc}. Berhenti dan menunggu pengguna; "
                "kirim pesan baru untuk memulai tugas baru."
            )
        except GuardViolation as exc:
            self.last_turn_failed = True
            self._finish_task("cancelled")
            return f"Guard: {exc}. Permintaan dihentikan."
        except RouterError as exc:
            self.last_turn_failed = True
            self._finish_task("paused")
            message = f"9Router error: {exc}"
            if isinstance(exc, RouterHTTPError) and exc.status_code == 401:
                message += (
                    f" (periksa {API_KEY_ENV}: env harus berisi key asli dari "
                    "dashboard 9Router tanpa tanda kurung; jalankan "
                    "`delta-harness status` untuk melihat peringatan placeholder)"
                )
            return message
        except Exception as exc:
            self.last_turn_failed = True
            self._finish_task("cancelled")
            return f"session error: {exc}"
        except BaseException:
            self._finish_task("cancelled")
            raise
        self._finish_task("completed")
        self.print_task_summary()
        return response if isinstance(response, str) else str(response)

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        try:
            self.conn.execute(
                "UPDATE sessions SET status = ?, total_turns = ?, "
                "total_tokens_used = ?, "
                "updated_at = strftime('%Y-%m-%dT%H:%M:%fZ','now') "
                "WHERE session_id = ?",
                (
                    "completed",
                    self.total_turns,
                    int(round(self.guard.session_budget_used)),
                    self.session_id,
                ),
            )
            self.conn.commit()
        except sqlite3.Error:
            pass
        finally:
            try:
                self.conn.close()
            except sqlite3.Error:
                pass
        if self._owns_client and self.client is not None:
            _close_async_resource(self.client)


# --- CLI ---------------------------------------------------------------------


def _resolve_config_option(
    config: Path | None,
) -> tuple[dict[str, Any], Path]:
    if config is not None:
        path = Path(config).resolve()
        return load_config(path), path
    found = find_config()
    if found is None:
        raise FileNotFoundError("harness.config.json not found")
    resolved = found.resolve()
    return load_config(resolved), resolved


def _print_status(
    console: Console, config_path: Path | None, model_override: str | None
) -> None:
    try:
        cfg, path = _resolve_config_option(config_path)
    except (FileNotFoundError, ValueError) as exc:
        console.print(f"[red]Config error: {exc}[/red]")
        raise typer.Exit(code=1)
    workspace = path.parent
    models_cfg = cfg.get("models", {}) or {}
    role = str(models_cfg.get("default_single_lane_role", "executor") or "executor")
    try:
        binding = resolve_model_binding(cfg, role, model_override=model_override)
        model_id = binding.model_id
    except ValueError:
        role_cfg = models_cfg.get(role) if isinstance(models_cfg, Mapping) else None
        model_id = str(role_cfg.get("id", "tidak diketahui")) if isinstance(role_cfg, Mapping) else "tidak diketahui"
    ledger_cfg = cfg.get("ledger", {}) or {}
    runtime_cfg = cfg.get("runtime", {}) or {}
    gateway_cfg = cfg.get("gateway", {}) or {}

    ledger_path = Path(ledger_cfg.get("db_path", ".delta_harness/ledger.db"))
    if not ledger_path.is_absolute():
        ledger_path = workspace / ledger_path
    usage_raw = runtime_cfg.get("global_usage_db")
    usage_text = "tidak dikonfigurasi"
    if usage_raw:
        usage_path = Path(usage_raw)
        if not usage_path.is_absolute():
            usage_path = workspace / usage_path
        usage_text = str(usage_path)
    raw_key = os.environ.get(API_KEY_ENV)
    key_state = "unset"
    key_warning: str | None = None
    if raw_key is not None and raw_key.strip():
        key_state = "set"
        issue = api_key_issue(raw_key)
        if issue is not None:
            key_warning = f"Peringatan: {API_KEY_ENV} {issue}."
    lines = [
        f"DeltaHarness v{__version__}",
        f"Config: {path}",
        f"Workspace: {workspace}",
        f"Model aktif ({role}): {model_id}",
        f"Gateway: {gateway_cfg.get('base_url', 'http://localhost:20128/v1')} "
        f"(versi {gateway_cfg.get('version', '0.6.3')})",
        f"Ledger DB: {ledger_path}",
        f"Global usage DB: {usage_text}",
        f"{API_KEY_ENV}: {key_state}",
    ]
    if key_warning is not None:
        lines.append(key_warning)
    console.print("\n".join(lines))


@app.command("status")
def status_command(
    config: Optional[Path] = typer.Option(
        None, "--config", help="Path to harness.config.json."
    ),
    model: Optional[str] = typer.Option(
        None, "--model", "-m", help="Override the active model id."
    ),
) -> None:
    """Show active config, database paths, model and API key presence."""
    _print_status(Console(), config, model)


@app.command("info")
def info_command(
    config: Optional[Path] = typer.Option(
        None, "--config", help="Path to harness.config.json."
    ),
    model: Optional[str] = typer.Option(
        None, "--model", "-m", help="Override the active model id."
    ),
) -> None:
    """Alias for status."""
    _print_status(Console(), config, model)


@app.command("export")
def export_command(
    config: Optional[Path] = typer.Option(
        None, "--config", help="Path to harness.config.json."
    ),
    ledger: Optional[Path] = typer.Option(
        None, "--ledger", help="Path to the project ledger DB."
    ),
    session: Optional[str] = typer.Option(
        None, "--session", "-s", help="Only export one session id."
    ),
    lane: Optional[str] = typer.Option(
        None, "--lane", help="Only export turns/files/receipts for one lane."
    ),
    output: Optional[Path] = typer.Option(
        None, "--output", "-o", help="Write the audit JSON to a file."
    ),
) -> None:
    """Export scrubbed turns per lane, file hashes and receipt outputs."""
    console = Console()
    try:
        cfg, config_path = _resolve_config_option(config)
    except (FileNotFoundError, ValueError) as exc:
        console.print(f"[red]Config error: {exc}[/red]")
        raise typer.Exit(code=1)

    if ledger is not None:
        ledger_path = Path(ledger)
    else:
        ledger_cfg = cfg.get("ledger", {}) or {}
        raw_path = ledger_cfg.get("db_path", ".delta_harness/ledger.db")
        ledger_path = Path(raw_path)
        if not ledger_path.is_absolute():
            ledger_path = config_path.parent / ledger_path
    if not ledger_path.is_file():
        console.print(f"[red]Ledger DB not found: {ledger_path}[/red]")
        raise typer.Exit(code=1)

    conn = db.connect(ledger_path)
    try:
        if session is not None:
            row = conn.execute(
                "SELECT 1 FROM sessions WHERE session_id = ?", (session,)
            ).fetchone()
            if row is None:
                console.print(f"[red]Session not found: {session}[/red]")
                raise typer.Exit(code=1)
        try:
            payload = db.export_audit(conn, session_id=session, lane=lane)
        except ValueError as exc:
            console.print(f"[red]{exc}[/red]")
            raise typer.Exit(code=1)
    finally:
        conn.close()

    text = json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True)
    if output is not None:
        out_path = Path(output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(text + "\n", encoding="utf-8")
        typer.echo(str(out_path))
    else:
        typer.echo(text)


def _resolve_usage_db_path(
    cfg: Mapping[str, Any],
    config_path: Path,
    usage_db: Path | None,
) -> Path | None:
    if usage_db is not None:
        return Path(usage_db)
    runtime_cfg = cfg.get("runtime", {}) or {}
    raw = runtime_cfg.get("global_usage_db") if isinstance(runtime_cfg, Mapping) else None
    if not raw:
        return None
    path = Path(str(raw))
    if not path.is_absolute():
        path = config_path.parent / path
    return path


@app.command("usage")
def usage_command(
    config: Optional[Path] = typer.Option(
        None, "--config", help="Path to harness.config.json."
    ),
    usage_db: Optional[Path] = typer.Option(
        None, "--usage-db", help="Path to the global usage DB."
    ),
    days: int = typer.Option(
        1, "--days", help="Report range: 1, 7, 14, or 30 days."
    ),
    today: Optional[str] = typer.Option(
        None, "--today", help="Override the report end date (YYYY-MM-DD)."
    ),
    rate: Optional[float] = typer.Option(
        None, "--rate", help="Store today's USD->IDR rate before reporting."
    ),
    rate_date: Optional[str] = typer.Option(
        None, "--rate-date", help="Date for --rate (YYYY-MM-DD; default today)."
    ),
    csv_output: bool = typer.Option(
        False, "--csv", help="Emit CSV instead of the text table."
    ),
    output: Optional[Path] = typer.Option(
        None, "--output", "-o", help="Write the report to a file."
    ),
) -> None:
    """Show token/cost usage for 1/7/14/30 days or export CSV (FR-14)."""
    console = Console()
    try:
        cfg, config_path = _resolve_config_option(config)
    except (FileNotFoundError, ValueError) as exc:
        console.print(f"[red]Config error: {exc}[/red]")
        raise typer.Exit(code=1)

    if days not in usage_mod.SUPPORTED_USAGE_DAYS:
        console.print(
            "[red]Rentang usage harus salah satu dari 1, 7, 14, 30 hari.[/red]"
        )
        raise typer.Exit(code=1)

    try:
        end_date = date.fromisoformat(today) if today else date.today()
        stored_rate_date = (
            date.fromisoformat(rate_date) if rate_date else end_date
        )
    except ValueError as exc:
        console.print(f"[red]Tanggal tidak valid: {exc}[/red]")
        raise typer.Exit(code=1)

    path = _resolve_usage_db_path(cfg, config_path, usage_db)
    if path is None:
        console.print(
            "[red]Global usage DB tidak dikonfigurasi "
            "(runtime.global_usage_db).[/red]"
        )
        raise typer.Exit(code=1)
    if rate is not None and rate <= 0:
        console.print("[red]--rate harus lebih besar dari 0.[/red]")
        raise typer.Exit(code=1)
    if not path.is_file():
        if rate is None:
            console.print(f"[red]Global usage DB tidak ditemukan: {path}[/red]")
            raise typer.Exit(code=1)
        db.init_global_usage_db(path)

    conn = db.connect(path)
    try:
        if rate is not None:
            db.upsert_exchange_rate(
                conn,
                rate_date=stored_rate_date.isoformat(),
                usd_to_idr=float(rate),
                source_name="manual",
            )
            conn.commit()
        report = usage_mod.build_usage_report(
            conn, days=days, today=end_date, config=cfg
        )
    finally:
        conn.close()

    vault = LocalTokenVault()
    text = (
        usage_mod.format_usage_csv(report, vault=vault)
        if csv_output
        else usage_mod.format_usage_report(report, vault=vault)
    )
    if output is not None:
        out_path = Path(output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(text + ("" if text.endswith("\n") else "\n"), encoding="utf-8")
        typer.echo(str(out_path))
        return
    if csv_output:
        typer.echo(text, nl=False)
    else:
        console.print(text, markup=False, highlight=False, soft_wrap=True)


def run_session(
    *,
    prompt: str | None = None,
    config_path: Path | None = None,
    model_override: str | None = None,
    non_interactive: bool = False,
    workspace: Path | None = None,
    client: Any | None = None,
    console: Console | None = None,
    confirm_fn: Callable[[str], bool] | None = None,
    session_id: str | None = None,
    ledger_path: Path | None = None,
    usage_db_path: Path | None = None,
) -> tuple[int, str]:
    """Run a CLI session; separated from Typer so tests can inject a client."""
    console = console or Console()
    try:
        cfg, path = _resolve_config_option(config_path)
    except (FileNotFoundError, ValueError) as exc:
        console.print(f"[red]Config error: {exc}[/red]")
        return 1, ""
    ws = Path(workspace).resolve() if workspace is not None else path.parent
    interactive = (not non_interactive) and prompt is None
    try:
        session = HarnessSession(
            stream=True,
            config=cfg,
            config_path=path,
            workspace=ws,
            model_override=model_override,
            client=client,
            console=console,
            confirm_fn=confirm_fn,
            interactive=interactive,
            session_id=session_id,
            ledger_path=ledger_path,
            usage_db_path=usage_db_path,
        )
    except Exception as exc:
        console.print(
            f"Session error: {exc}",
            markup=False,
            highlight=False,
            soft_wrap=True,
        )
        return 1, ""
    if interactive:
        session.stream_prefix = "Assistant> "
    outputs: list[str] = []
    exit_code = 0
    try:
        if prompt is not None:
            response = session.process_message(prompt)
            if session.last_turn_failed:
                exit_code = 1
            if not session.last_response_streamed:
                console.print(response)
            outputs.append(response)
        elif non_interactive:
            data = ""
            try:
                if not sys.stdin.isatty():
                    data = sys.stdin.read()
            except (OSError, ValueError):
                data = ""
            if data.strip():
                response = session.process_message(data)
                if session.last_turn_failed:
                    exit_code = 1
                if not session.last_response_streamed:
                    console.print(response)
                outputs.append(response)
            else:
                console.print(
                    "[yellow]Non-interactive membutuhkan --prompt/-p atau stdin.[/yellow]"
                )
        else:
            console.print(
                f"[bold]DeltaHarness v{__version__}[/bold] | "
                f"model: {session.active_model_id} | sesi: {session.session_id} | "
                "/exit untuk keluar"
            )
            while True:
                try:
                    user_input = input("You> ")
                except (EOFError, KeyboardInterrupt):
                    break
                if user_input.strip().lower() in {"/exit", "/quit"}:
                    break
                if not user_input.strip():
                    continue
                command = user_input.strip()
                if command.lower() == "/context":
                    session.print_context()
                    continue
                if command.lower().startswith("/usage"):
                    parts = command.split()
                    usage_days = 1
                    if len(parts) > 1:
                        try:
                            usage_days = int(parts[1].removesuffix("d"))
                        except ValueError:
                            usage_days = -1
                    if usage_days not in usage_mod.SUPPORTED_USAGE_DAYS:
                        console.print(
                            "Format: /usage [1|7|14|30]",
                            markup=False,
                            highlight=False,
                        )
                        continue
                    session.print_usage(usage_days)
                    continue
                response = session.process_message(user_input)
                if session.last_turn_failed:
                    exit_code = 1
                if not session.last_response_streamed:
                    console.print(f"Assistant> {response}")
                outputs.append(response)
    finally:
        session.close()
    return exit_code, "\n".join(outputs)


@app.callback(invoke_without_command=True)
def _root(
    ctx: typer.Context,
    model: Optional[str] = typer.Option(
        None, "--model", "-m", help="Override model id (default: models.executor)."
    ),
    config: Optional[Path] = typer.Option(
        None, "--config", help="Path to harness.config.json."
    ),
    prompt: Optional[str] = typer.Option(
        None, "--prompt", "-p", help="One prompt for a single non-shell task."
    ),
    non_interactive: bool = typer.Option(
        False,
        "--non-interactive",
        help="Disable confirmations; shell and protected paths are denied.",
    ),
    session: Optional[str] = typer.Option(
        None, "--session", "-s", help="Resume or set the session id."
    ),
) -> None:
    """Start the single-lane DeltaHarness session."""
    if ctx.invoked_subcommand is not None:
        return
    code, _ = run_session(
        prompt=prompt,
        config_path=config,
        model_override=model,
        non_interactive=non_interactive,
        session_id=session,
    )
    if code != 0:
        raise typer.Exit(code=code)


if __name__ == "__main__":  # pragma: no cover
    app()
