"""Headless state reducer for the read-only Delta Cockpit TUI.

The reducer is deliberately independent from Textual so it can be tested
quickly and deterministically.  It only accepts :class:`ScrubbedText` payloads
from :mod:`delta_harness.tui.events`; raw strings are rejected.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field

from delta_harness.compiler.vault import ScrubbedText
from delta_harness.tui import events as ev

__all__ = [
    "CockpitState",
    "FileLine",
    "JitRuleView",
    "LearningView",
    "PlanHistoryView",
    "RailEntry",
    "ReceiptDetailView",
    "RefDetailView",
    "SubagentView",
    "TranscriptEntry",
    "reduce_event",
    "reduce_events",
]

_DEFAULT_MAX_TRANSCRIPT_ENTRIES = 200
_DEFAULT_MAX_TRANSCRIPT_CHARS = 100_000
_DEFAULT_MAX_RAIL_ENTRIES = 200
_TRUNCATED_SUFFIX = "\n... [dipotong]"

_MARKER_RE = re.compile(r"(\[REF:[^\]]+\]|\[SEC_\d+\])")
_JIT_HEADER_RE = re.compile(r"aktif\s+(\d+)\s*/\s*tersedia\s+(\d+)")
_PATCH_TOOLS = {"patch_symbol", "write_file", "replace_text"}
_PATCH_DIFF_PREFIX = "... diff truncated"
_TOOL_DETAIL_KEYS: dict[str, tuple[str, ...]] = {
    "shell": ("command",),
    "ripgrep": ("pattern", "path"),
    "inspect_receipt": ("receipt_id",),
    "rehydrate_ref": ("file_id", "line_range"),
    "websearch": ("query",),
    "webfetch": ("url",),
    "glob": ("pattern", "path"),
    "list_dir": ("path",),
    "delete_file": ("path",),
}


def _parse_json_object(text: str) -> dict[str, object] | None:
    try:
        value = json.loads(str(text or ""))
    except (TypeError, ValueError):
        return None
    return value if isinstance(value, dict) else None


def _tool_error_code(text: str) -> str:
    payload = _parse_json_object(text)
    if payload is None:
        return ""
    return str(payload.get("error") or "").strip()


def _tool_arguments(arguments: str) -> dict[str, object]:
    payload = _parse_json_object(arguments)
    return payload or {}


def _tool_rail_detail(tool_name: str, arguments: str) -> str:
    """Return a one-line rail hint; dedicated zoom/patch rows carry details."""
    if tool_name in {"read_zoom", "patch_symbol"}:
        return ""
    args = _tool_arguments(arguments)
    keys = _TOOL_DETAIL_KEYS.get(
        tool_name, ("path", "receipt_id", "pattern", "command", "file_id")
    )
    for key in keys:
        value = args.get(key)
        if isinstance(value, str) and value.strip():
            return " ".join(value.split())[:32]
    return ""


def _diff_counts(text: str) -> tuple[int, int]:
    plus = 0
    minus = 0
    for raw in str(text or "").splitlines():
        if raw.startswith(_PATCH_DIFF_PREFIX):
            continue
        if raw.startswith("+") and not raw.startswith("+++"):
            plus += 1
        elif raw.startswith("-") and not raw.startswith("---"):
            minus += 1
    return plus, minus


def _text(value: object, *, field_name: str = "text") -> str:
    if not isinstance(value, ScrubbedText):
        raise TypeError(
            f"UI state only accepts ScrubbedText for {field_name}, "
            f"got {type(value).__name__}"
        )
    return value.text


def _optional_text(value: object, *, field_name: str) -> str | None:
    if value is None:
        return None
    return _text(value, field_name=field_name)


def _clip(text: str, limit: int) -> str:
    if limit <= 0:
        return ""
    if len(text) <= limit:
        return text
    if limit <= len(_TRUNCATED_SUFFIX):
        return text[:limit]
    return text[: limit - len(_TRUNCATED_SUFFIX)] + _TRUNCATED_SUFFIX


@dataclass
class TranscriptEntry:
    kind: str
    text: str
    title: str = ""
    streaming: bool = False
    ok: bool | None = None
    error_code: str = ""
    tool_name: str = ""
    call_id: str = ""
    turn: int = 0
    epoch: int = 0


@dataclass
class RailEntry:
    kind: str
    label: str
    detail: str = ""
    turn: int = 0
    epoch: int = 0
    ok: bool | None = None
    error_code: str = ""


@dataclass(frozen=True)
class FileLine:
    path: str
    visible_ranges: str
    zoom_level: str = ""
    file_id: str = ""
    hash_short: str = ""
    rehydrate_count: int = 0
    in_active_context: bool = True
    last_seen_epoch: int = 0


@dataclass(frozen=True)
class ReceiptDetailView:
    receipt_id: str
    tool_name: str
    header: str
    pointer: str
    command: str
    bytes_info: str
    created_at: str
    top_error: str = ""
    artifact_preview: str = ""


@dataclass(frozen=True)
class RefDetailView:
    file_id: str
    path: str
    visible_ranges: str
    hash_short: str
    rehydrate_count: int = 0
    promote_pending: bool = False
    last_seen_epoch: int = 0


@dataclass(frozen=True)
class JitRuleView:
    card_id: str
    source: str
    title: str
    risk_level: str
    body_preview: str
    active: bool = False


@dataclass(frozen=True)
class PlanHistoryView:
    plan_id: str
    version: int
    status: str
    targets: str
    updated_at: str
    feedback: str = ""


@dataclass(frozen=True)
class LearningView:
    learning_id: str
    category: str
    status: str
    hits: int
    rule_line: str


@dataclass(frozen=True)
class SubagentView:
    task_id: str
    agent: str
    mode: str
    status: str
    summary: str


@dataclass
class CockpitState:
    max_transcript_entries: int = _DEFAULT_MAX_TRANSCRIPT_ENTRIES
    max_transcript_chars: int = _DEFAULT_MAX_TRANSCRIPT_CHARS
    max_rail_entries: int = _DEFAULT_MAX_RAIL_ENTRIES

    # Top status bar
    session_id: str = ""
    model_id: str = ""
    lane: str = "executor"
    role: str = "executor"
    context_limit: int = 0
    output_limit: int = 0
    busy: bool = False
    task_id: str | None = None
    usage_status: str = "unknown"
    connection: str = "unknown"
    provider: str = ""
    input_tokens: int | None = None
    cached_tokens: int | None = None
    output_tokens: int | None = None
    turns_used: int = 0
    max_turns_per_task: int = 0
    task_budget_used: float = 0.0
    max_tokens_per_task: int = 0
    session_cost_idr: float | None = None
    cost_unknown: bool = False
    currency: str = "IDR"
    context_tokens: int | None = None
    cache_ratio: float | None = None
    cache_status: str = "unknown"
    cache_ttl_seconds: int | None = None
    cache_ttl_label: str = ""
    cache_ttl_api: str = ""
    cache_expires_at: float | None = None
    cache_free: bool = False
    last_failed: bool = False
    last_turn_ok: bool | None = None
    turn_counter: int = 0
    turn_status: dict[int, bool] = field(default_factory=dict)
    path_denied_count: int = 0
    secret_handles: list[str] = field(default_factory=list)

    # Transcript and rail (bounded)
    transcript: list[TranscriptEntry] = field(default_factory=list)
    dropped_transcript_entries: int = 0
    rail: list[RailEntry] = field(default_factory=list)
    dropped_rail_entries: int = 0

    # Delta Inspector (read-only)
    capsule_pinned: str = ""
    capsule_frozen: str = ""
    capsule_window: str = ""
    pinned_hash: str = ""
    epoch_number: int = 0
    fence_tokens: int = 0
    inspector_total_tokens: int = 0
    budget_lines: list[str] = field(default_factory=list)
    file_ledger: list[FileLine] = field(default_factory=list)
    jit_rules: list[str] = field(default_factory=list)
    jit_active_count: int | None = None
    jit_available_count: int | None = None
    jit_cards: list[str] = field(default_factory=list)
    receipts: list[str] = field(default_factory=list)
    context_text: str = ""
    usage_text: str = ""
    model_text: str = ""
    mode_text: str = ""
    command_panel_open: bool = False
    command_panel_kind: str = ""
    command_panel_title: str = ""
    command_panel_text: str = ""
    notice_text: str = ""
    notice_level: str = ""
    notice_seq: int = 0
    notice_source: str = ""
    snapshot_received: bool = False
    pinned_tokens: int | None = None
    frozen_tokens: int | None = None
    window_tokens: int | None = None
    pinned_hash_full: str = ""
    gateway_endpoint: str = ""
    tool_schema_tokens: int | None = None
    tool_schema_count: int | None = None
    plan_id: str = ""
    plan_version: int = 0
    plan_status: str = ""
    plan_markdown: str = ""
    plan_target_files: list[str] = field(default_factory=list)
    plan_token_estimate: int = 0
    plan_awaiting_approval: bool = False
    plan_require_plan_approval: bool = True
    receipt_details: list[ReceiptDetailView] = field(default_factory=list)
    ref_details: list[RefDetailView] = field(default_factory=list)
    jit_details: list[JitRuleView] = field(default_factory=list)
    plan_history: list[PlanHistoryView] = field(default_factory=list)
    checkpoint_meta: str = ""
    checkpoint_lines: list[str] = field(default_factory=list)
    learnings: list[LearningView] = field(default_factory=list)
    subagents: list[SubagentView] = field(default_factory=list)
    search_query: str = ""
    search_match_count: int = 0
    search_match_index: int = 0

    _seen_markers: set[str] = field(default_factory=set, repr=False)
    _tool_calls: dict[str, tuple[str, str]] = field(default_factory=dict, repr=False)
    _last_jit_signature: tuple[object, ...] | None = field(default=None, repr=False)
    _streamed_this_turn: str = field(default="", repr=False)

    # --- bounded storage helpers ------------------------------------------
    def _trim_transcript(self) -> None:
        if self.max_transcript_entries > 0:
            while len(self.transcript) > self.max_transcript_entries:
                self.transcript.pop(0)
                self.dropped_transcript_entries += 1
        if self.max_transcript_chars > 0:
            while (
                len(self.transcript) > 1
                and sum(len(item.text) for item in self.transcript)
                > self.max_transcript_chars
            ):
                self.transcript.pop(0)
                self.dropped_transcript_entries += 1
            if self.transcript:
                total = sum(len(item.text) for item in self.transcript)
                if total > self.max_transcript_chars:
                    newest = self.transcript[-1]
                    newest.text = _clip(newest.text, self.max_transcript_chars)

    def _add_transcript(
        self,
        kind: str,
        text: str,
        *,
        title: str = "",
        streaming: bool = False,
        ok: bool | None = None,
        error_code: str = "",
        tool_name: str = "",
        call_id: str = "",
        turn: int | None = None,
        epoch: int | None = None,
    ) -> None:
        if (
            kind != "assistant"
            and self.transcript
            and self.transcript[-1].kind == "assistant"
            and self.transcript[-1].streaming
        ):
            self.transcript[-1].streaming = False
        limit = self.max_transcript_chars or len(text)
        self.transcript.append(
            TranscriptEntry(
                kind=kind,
                text=_clip(text, limit),
                title=title,
                streaming=streaming,
                ok=ok,
                error_code=error_code,
                tool_name=tool_name,
                call_id=call_id,
                turn=self.turn_counter if turn is None else turn,
                epoch=self.epoch_number if epoch is None else epoch,
            )
        )
        self._trim_transcript()

    def _add_rail(
        self,
        kind: str,
        label: str,
        detail: str = "",
        *,
        ok: bool | None = None,
        error_code: str = "",
    ) -> None:
        self.rail.append(
            RailEntry(
                kind=kind,
                label=label,
                detail=detail,
                turn=self.turn_counter,
                epoch=self.epoch_number,
                ok=ok,
                error_code=error_code,
            )
        )
        if self.max_rail_entries > 0:
            while len(self.rail) > self.max_rail_entries:
                self.rail.pop(0)
                self.dropped_rail_entries += 1

    def _add_markers(self, text: str) -> None:
        for match in _MARKER_RE.finditer(text):
            marker = match.group(1)
            if marker in self._seen_markers:
                continue
            self._seen_markers.add(marker)
            if marker.startswith("[REF:"):
                self._add_rail("ref", marker)
            else:
                self._add_rail("secret", marker)
                self.secret_handles.append(marker)

    def _append_stream(self, text: str) -> None:
        if self.transcript and self.transcript[-1].kind == "assistant" and self.transcript[-1].streaming:
            combined = self.transcript[-1].text + text
            limit = self.max_transcript_chars or len(combined)
            # Keep the live tail visible while coalescing until a final result.
            if len(combined) > limit and limit > 0:
                keep = max(1, limit - len(_TRUNCATED_SUFFIX))
                combined = combined[-keep:]
                combined = _TRUNCATED_SUFFIX.lstrip("\n") + combined
                if len(combined) > limit:
                    combined = combined[-limit:]
            self.transcript[-1].text = combined
            self._streamed_this_turn = combined
            return
        self._append_assistant(text, streaming=True)
        self._streamed_this_turn = text

    def _append_assistant(self, text: str, *, streaming: bool) -> None:
        self._add_transcript("assistant", text, streaming=streaming)
        self._add_markers(text)

    def _finalize_streaming(self, final_text: str | None = None) -> bool:
        if not self.transcript:
            return False
        last = self.transcript[-1]
        if not (last.kind == "assistant" and last.streaming):
            return False
        if final_text:
            last.text = _clip(final_text, self.max_transcript_chars or len(final_text))
            self._add_markers(final_text)
        else:
            self._add_markers(last.text)
        last.streaming = False
        self._trim_transcript()
        return True

    def _apply_jit_snapshot(self) -> None:
        active: int | None = None
        available: int | None = None
        cards: list[str] = []
        if self.jit_rules:
            match = _JIT_HEADER_RE.search(self.jit_rules[0])
            if match is not None:
                active = int(match.group(1))
                available = int(match.group(2))
                cards = [
                    rule.strip()
                    for rule in self.jit_rules[1:]
                    if rule.strip() and not rule.strip().startswith("(")
                ]
        self.jit_active_count = active
        self.jit_available_count = available
        self.jit_cards = cards
        if active is None:
            return
        signature = (active, available, tuple(cards))
        if signature == self._last_jit_signature:
            return
        self._last_jit_signature = signature
        detail = f"aktif {active} / tersedia {available}"
        if cards:
            detail += ": " + ", ".join(cards[:4])
        self._add_rail("jit", "JIT", detail, ok=True)

    # --- reducer -----------------------------------------------------------
    def apply(self, event: object) -> "CockpitState":
        if isinstance(event, ev.SessionInfoEvent):
            self.session_id = _text(event.session_id, field_name="session_id")
            self.model_id = _text(event.model_id, field_name="model_id")
            self.lane = _text(event.lane, field_name="lane")
            self.role = _text(event.role, field_name="role")
            self.context_limit = int(event.context_limit)
            self.output_limit = int(event.output_limit)
            endpoint = getattr(event, "gateway_endpoint", None)
            if endpoint is not None:
                self.gateway_endpoint = _text(endpoint, field_name="gateway_endpoint")
            else:
                self.gateway_endpoint = ""
            provider = getattr(event, "provider", None)
            if provider is not None:
                self.provider = _text(provider, field_name="provider")
            else:
                self.provider = ""
            return self

        if isinstance(event, ev.StartupErrorEvent):
            text = _text(event.text, field_name="text")
            self.connection = "error"
            self.last_failed = True
            self.last_turn_ok = False
            self.notice_text = text
            self.notice_level = "error"
            self.notice_source = "startup"
            self.notice_seq += 1
            self._add_transcript("error", text, title="startup")
            self._add_rail(
                "error", "startup", text.splitlines()[0][:80] if text else ""
            )
            self._add_markers(text)
            return self

        if isinstance(event, ev.UserMessageEvent):
            text = _text(event.text, field_name="text")
            self.lane = _text(event.lane, field_name="lane")
            self._streamed_this_turn = ""
            self.turn_counter += 1
            self._add_transcript("user", text)
            self._add_rail("turn", f"T{self.turn_counter}", text.splitlines()[0][:60] if text else "")
            self._add_markers(text)
            return self

        if isinstance(event, ev.StreamDeltaEvent):
            self.lane = _text(event.lane, field_name="lane")
            self._append_stream(_text(event.text, field_name="text"))
            return self

        if isinstance(event, ev.StreamResetEvent):
            reason = _text(event.reason, field_name="reason")
            self.lane = _text(event.lane, field_name="lane")
            if event.cancelled_partial and self.transcript:
                last = self.transcript[-1]
                if last.kind == "assistant" and last.streaming:
                    limit = self.max_transcript_chars or len(last.text) + 13
                    suffix = " [dibatalkan]"
                    if limit <= len(suffix):
                        last.text = suffix[:limit]
                    elif len(last.text) + len(suffix) <= limit:
                        last.text = last.text + suffix
                    else:
                        body = last.text[: max(0, limit - len(suffix))]
                        last.text = body + suffix
                    last.streaming = False
            self._add_rail("reset", "dibatalkan" if event.cancelled_partial else "reset", reason)
            self._streamed_this_turn = ""
            return self

        if isinstance(event, ev.ToolCallEvent):
            call_id = _text(event.call_id, field_name="call_id")
            tool_name = _text(event.tool_name, field_name="tool_name")
            arguments = _text(event.arguments, field_name="arguments")
            self.lane = _text(event.lane, field_name="lane")
            self._finalize_streaming()
            self._tool_calls[call_id] = (tool_name, arguments)
            self._add_transcript(
                "tool_call",
                f"{tool_name}({arguments})",
                title=tool_name,
                tool_name=tool_name,
                call_id=call_id,
            )
            self._add_rail(
                "tool", tool_name, _tool_rail_detail(tool_name, arguments)
            )
            if tool_name == "read_zoom":
                args = _tool_arguments(arguments)
                path = str(args.get("path") or "").strip()
                level = str(args.get("level") or "").strip()
                detail = " ".join(part for part in (path, level) if part)
                if not detail:
                    detail = arguments[:80]
                self._add_rail("zoom", "zoom", detail, ok=True)
            self._add_markers(arguments)
            return self

        if isinstance(event, ev.ToolResultEvent):
            call_id = _text(event.call_id, field_name="call_id")
            tool_name = _text(event.tool_name, field_name="tool_name")
            text = _text(event.text, field_name="text")
            self.lane = _text(event.lane, field_name="lane")
            error_code = "" if event.ok else _tool_error_code(text)
            if error_code == "path_denied":
                self.path_denied_count += 1
            call_info = self._tool_calls.pop(call_id, None)
            args_text = call_info[1] if call_info is not None else ""
            self._add_transcript(
                "tool_result",
                text,
                title=tool_name,
                ok=bool(event.ok),
                error_code=error_code,
                tool_name=tool_name,
                call_id=call_id,
            )
            self._add_rail(
                "tool_result",
                tool_name,
                "",
                ok=bool(event.ok),
                error_code=error_code,
            )
            if event.ok and tool_name in _PATCH_TOOLS:
                args = _tool_arguments(args_text)
                path = str(args.get("path") or "").strip()
                header = text.splitlines()[0].strip() if text else ""
                plus, minus = _diff_counts(text)
                if tool_name == "patch_symbol" and header.startswith("patched "):
                    detail = header[len("patched ") :].strip()
                else:
                    detail = path or header
                if plus or minus:
                    detail = f"{detail} (+{plus} -{minus})".strip()
                if detail:
                    self._add_rail("patch", "patch", detail, ok=True)
            elif event.ok and not error_code and text:
                header = text.splitlines()[0].strip()
                if header.startswith("patched "):
                    target = header[len("patched ") :].strip()
                    plus, minus = _diff_counts(text)
                    if plus or minus:
                        target = f"{target} (+{plus} -{minus})".strip()
                    self._add_rail("patch", "patch", target, ok=True)
            self._add_markers(text)
            return self

        if isinstance(event, ev.ReceiptEvent):
            receipt_id = _text(event.receipt_id, field_name="receipt_id")
            tool_name = _text(event.tool_name, field_name="tool_name")
            pointer = _text(event.pointer, field_name="pointer")
            self.lane = _text(event.lane, field_name="lane")
            line = pointer.splitlines()[0] if pointer else receipt_id
            receipt_line = f"{receipt_id} {tool_name}: {line}".strip()
            if receipt_line not in self.receipts:
                self.receipts.insert(0, receipt_line)
                del self.receipts[30:]
            self._add_transcript(
                "receipt", pointer or receipt_id, title=receipt_id, ok=True
            )
            self._add_rail("receipt", receipt_id, line)
            return self

        if isinstance(event, ev.WarningEvent):
            text = _text(event.text, field_name="text")
            kind = "error" if event.level == "error" else "warning"
            transient = bool(getattr(event, "transient", False))
            if transient:
                duplicate = (
                    self.notice_text == text
                    and self.notice_source == str(event.source)
                    and self.notice_level == kind
                )
                self.notice_text = text
                self.notice_level = kind
                self.notice_source = str(event.source)
                self.notice_seq += 1
                if duplicate:
                    return self
                # Transient notices live only in the dedicated notice line;
                # they never append warning cards to the transcript.
                return self
            if "dibatalkan oleh pengguna" in text.lower() and self.turn_counter:
                self.turn_status[self.turn_counter] = False
                self.last_turn_ok = False
                self.last_failed = True
                for entry in reversed(self.rail):
                    if (
                        entry.kind == "turn"
                        and entry.label == f"T{self.turn_counter}"
                    ):
                        entry.ok = False
                        break
            self._add_transcript(kind, text, title=event.source)
            self._add_rail(kind, event.source, text.splitlines()[0][:80] if text else "")
            self._add_markers(text)
            return self

        if isinstance(event, ev.UsageEvent):
            self.model_id = _text(event.model_id, field_name="model_id")
            self.lane = _text(event.lane, field_name="lane")
            self.usage_status = _text(event.usage_status, field_name="usage_status")
            self.connection = (
                "error" if self.usage_status == "failed" else "ok"
            )
            self.input_tokens = event.input_tokens
            self.cached_tokens = event.cached_tokens
            self.output_tokens = event.output_tokens
            self.context_tokens = event.input_tokens
            if event.input_tokens is not None:
                # Keep the status bar and inspector Kapsul total in sync: the
                # provider-reported input tokens are the authoritative request
                # context total for this turn, and any stale snapshot from an
                # earlier turn must not show a different number.
                self.inspector_total_tokens = int(event.input_tokens)
            self.context_limit = int(event.context_limit)
            self.output_limit = int(event.output_limit)
            self.turns_used = int(event.turns_used)
            self.max_turns_per_task = int(event.max_turns_per_task)
            self.task_budget_used = float(event.task_budget_used)
            self.max_tokens_per_task = int(event.max_tokens_per_task)
            self.session_cost_idr = event.session_cost_idr
            self.cost_unknown = bool(event.cost_unknown)
            self.cache_free = bool(getattr(event, "cache_free", False))
            self.currency = _text(event.currency, field_name="currency")
            if (
                event.input_tokens is not None
                and int(event.input_tokens) > 0
                and event.cached_tokens is not None
            ):
                self.cache_ratio = float(event.cached_tokens) / float(event.input_tokens)
            elif event.input_tokens is None:
                self.cache_ratio = None
            self.budget_lines = [
                _text(line, field_name="meter_lines") for line in event.meter_lines
            ]
            self.cache_status = (
                _text(event.cache_status, field_name="cache_status")
                if event.cache_status is not None
                else "unknown"
            )
            self.cache_ttl_seconds = (
                int(event.cache_ttl_seconds)
                if event.cache_ttl_seconds is not None
                else None
            )
            self.cache_ttl_label = (
                _optional_text(event.cache_ttl_label, field_name="cache_ttl_label")
                or ""
            )
            self.cache_ttl_api = (
                _optional_text(event.cache_ttl_api, field_name="cache_ttl_api")
                or ""
            )
            self.cache_expires_at = (
                float(event.cache_expires_at)
                if event.cache_expires_at is not None
                else None
            )
            return self

        if isinstance(event, ev.EpochFlushEvent):
            lane = _text(event.lane, field_name="lane")
            reason = _text(event.reason, field_name="reason")
            self.epoch_number = int(event.to_epoch)
            self._add_rail(
                "epoch",
                f"Epoch {int(event.to_epoch)}",
                f"{lane} {reason} saved~{int(event.saved_tokens_est)}".strip(),
            )
            return self

        if isinstance(event, ev.RouterAttemptEvent):
            kind = _text(event.kind, field_name="kind")
            model_id = _text(event.model_id, field_name="model_id")
            failed = _optional_text(event.failed_model_id, field_name="failed_model_id")
            reason = _text(event.reason, field_name="reason")
            line = _text(event.line, field_name="line")
            self.lane = _text(event.lane, field_name="lane")
            label = "fallback" if kind == "fallback" else "retry"
            self.connection = "retry"
            self._add_rail(
                label,
                f"Router {label} #{event.attempt}",
                f"{model_id} {reason}".strip(),
            )
            self._add_transcript("warning", line, title="router")
            self._add_markers(line)
            return self

        if isinstance(event, ev.TurnResultEvent):
            text = _text(event.text, field_name="text")
            self.lane = _text(event.lane, field_name="lane")
            self.last_failed = bool(event.failed)
            self.last_turn_ok = not bool(event.failed)
            self.busy = False
            if self.turn_counter:
                self.turn_status[self.turn_counter] = not bool(event.failed)
                for entry in reversed(self.rail):
                    if entry.kind == "turn" and entry.label == f"T{self.turn_counter}":
                        entry.ok = not bool(event.failed)
                        break
            if event.failed:
                lowered = text.lower()
                if "9router error" in lowered or "router" in lowered:
                    self.connection = "error"
            else:
                self.connection = "ok"
            streamed_text = self._streamed_this_turn
            had_stream = self._finalize_streaming(None)
            if not streamed_text and had_stream:
                streamed_text = self.transcript[-1].text
            if event.failed:
                if text:
                    last_error = (
                        self.transcript[-1].text
                        if self.transcript and self.transcript[-1].kind in {"error", "warning"}
                        else None
                    )
                    if last_error != text:
                        self._add_transcript("error", text, title="session")
                    self._add_markers(text)
                    first_line = text.splitlines()[0].strip()[:120]
                    if first_line.lower().startswith("loop guard"):
                        self._add_rail(
                            "loop_guard",
                            "Loop Guard",
                            first_line,
                            ok=False,
                        )
                    elif first_line:
                        self._add_rail("error", "session", first_line, ok=False)
            elif event.streamed:
                if text and streamed_text and text != streamed_text:
                    self._add_transcript("assistant", text, title="notice")
                    self._add_markers(text)
                # Non-streaming plans/reports are already rendered via ReportEvent.
            else:
                if text and text != streamed_text:
                    self._append_assistant(text, streaming=False)
            self._streamed_this_turn = ""
            return self

        if isinstance(event, ev.BusyEvent):
            self.busy = bool(event.busy)
            self.task_id = _optional_text(event.task_id, field_name="task_id")
            return self

        if isinstance(event, ev.PlanEvent):
            plan_id = _text(event.plan_id, field_name="plan_id")
            status = _text(event.status, field_name="status")
            markdown = _text(event.plan_markdown, field_name="plan_markdown")
            targets = [
                _text(item, field_name="target_files")
                for item in event.target_files
            ]
            version = int(event.version)
            # The Planner answer is the plan markdown itself. Drop the
            # streamed assistant copy so the plan appears exactly once.
            if self.transcript and markdown.strip():
                last = self.transcript[-1]
                md = markdown.strip()
                if (
                    last.kind == "assistant"
                    and last.streaming
                    and (
                        last.text.strip() == md
                        or md in last.text
                        or last.text.strip() in md
                    )
                ):
                    self.transcript.pop()
                    self._streamed_this_turn = ""
            is_new = (
                plan_id != self.plan_id
                or version != self.plan_version
                or status == "draft"
            )
            self.plan_id = plan_id
            self.plan_version = version
            self.plan_status = status
            self.plan_markdown = markdown
            self.plan_target_files = targets
            self.plan_token_estimate = int(event.token_estimate)
            self.plan_awaiting_approval = bool(event.awaiting_approval)
            self.plan_require_plan_approval = bool(event.require_plan_approval)
            if is_new:
                self._add_transcript(
                    "plan",
                    markdown or f"{plan_id} v{version} {status}",
                    title=f"{plan_id} v{version} {status}",
                )
                self._add_rail(
                    "plan",
                    plan_id,
                    f"v{version} {status}",
                    ok=status == "draft",
                )
            self._add_markers(markdown)
            for target in targets:
                self._add_markers(target)
            return self

        if isinstance(event, ev.ReportEvent):
            title = _text(event.title, field_name="title")
            text = _text(event.text, field_name="text")
            kind = (
                event.kind
                if event.kind in {"context", "usage", "model", "mode", "effort"}
                else "report"
            )
            self._add_transcript(kind, text, title=title)
            if kind == "context":
                self.context_text = text
            elif kind == "usage":
                self.usage_text = text
            elif kind == "model":
                self.model_text = text
            elif kind == "mode":
                self.mode_text = text
            if kind in {"model", "mode", "effort"}:
                # Legacy bottom command panel removed; notices handle these.
                self.command_panel_kind = kind
                self.command_panel_title = title
                self.command_panel_text = text
                self.command_panel_open = False
            elif kind in {"context", "usage"}:
                # /context and /usage render in CommandOverlayModal only; never
                # open/populate a legacy bottom #command-panel behind it.
                self.command_panel_open = False
            self._add_markers(text)
            return self

        if isinstance(event, ev.InspectionSnapshotEvent):
            self.capsule_pinned = _text(event.capsule_pinned, field_name="capsule_pinned")
            self.capsule_frozen = _text(event.capsule_frozen, field_name="capsule_frozen")
            self.capsule_window = _text(event.capsule_window, field_name="capsule_window")
            self.pinned_hash = _text(event.pinned_hash, field_name="pinned_hash")
            self.epoch_number = int(event.epoch_number)
            self.context_limit = int(event.context_limit)
            self.fence_tokens = int(event.fence_tokens)
            self.inspector_total_tokens = int(event.total_tokens)
            self.context_tokens = int(event.total_tokens)
            self.budget_lines = [
                _text(line, field_name="budget_lines") for line in event.budget_lines
            ]
            self.file_ledger = [
                FileLine(
                    path=_text(row.path, field_name="file_ledger.path"),
                    visible_ranges=_text(row.visible_ranges, field_name="file_ledger.visible_ranges"),
                    zoom_level=_text(row.zoom_level, field_name="file_ledger.zoom_level"),
                    file_id=_optional_text(
                        getattr(row, "file_id", None),
                        field_name="file_ledger.file_id",
                    )
                    or "",
                    hash_short=_optional_text(
                        getattr(row, "hash_short", None),
                        field_name="file_ledger.hash_short",
                    )
                    or "",
                    rehydrate_count=int(getattr(row, "rehydrate_count", 0) or 0),
                    in_active_context=bool(
                        getattr(row, "in_active_context", True)
                    ),
                    last_seen_epoch=int(getattr(row, "last_seen_epoch", 0) or 0),
                )
                for row in event.file_ledger
            ]
            self.jit_rules = [
                _text(rule, field_name="jit_rules") for rule in event.jit_rules
            ]
            self._apply_jit_snapshot()
            self.receipts = [
                _text(receipt, field_name="receipts") for receipt in event.receipts
            ]
            self.receipt_details = [
                ReceiptDetailView(
                    receipt_id=_text(
                        item.receipt_id, field_name="receipt_details.receipt_id"
                    ),
                    tool_name=_text(
                        item.tool_name, field_name="receipt_details.tool_name"
                    ),
                    header=_text(item.header, field_name="receipt_details.header"),
                    pointer=_text(item.pointer, field_name="receipt_details.pointer"),
                    command=_text(item.command, field_name="receipt_details.command"),
                    bytes_info=_text(
                        item.bytes_info, field_name="receipt_details.bytes_info"
                    ),
                    created_at=_text(
                        item.created_at, field_name="receipt_details.created_at"
                    ),
                    top_error=_optional_text(
                        getattr(item, "top_error", None),
                        field_name="receipt_details.top_error",
                    )
                    or "",
                    artifact_preview=_optional_text(
                        getattr(item, "artifact_preview", None),
                        field_name="receipt_details.artifact_preview",
                    )
                    or "",
                )
                for item in getattr(event, "receipt_details", ())
            ]
            self.ref_details = [
                RefDetailView(
                    file_id=_text(item.file_id, field_name="ref_details.file_id"),
                    path=_text(item.path, field_name="ref_details.path"),
                    visible_ranges=_text(
                        item.visible_ranges, field_name="ref_details.visible_ranges"
                    ),
                    hash_short=_text(
                        item.hash_short, field_name="ref_details.hash_short"
                    ),
                    rehydrate_count=int(getattr(item, "rehydrate_count", 0) or 0),
                    promote_pending=bool(
                        getattr(item, "promote_pending", False)
                    ),
                    last_seen_epoch=int(getattr(item, "last_seen_epoch", 0) or 0),
                )
                for item in getattr(event, "ref_details", ())
            ]
            self.jit_details = [
                JitRuleView(
                    card_id=_text(item.card_id, field_name="jit_details.card_id"),
                    source=_text(item.source, field_name="jit_details.source"),
                    title=_text(item.title, field_name="jit_details.title"),
                    risk_level=_text(
                        item.risk_level, field_name="jit_details.risk_level"
                    ),
                    body_preview=_text(
                        item.body_preview, field_name="jit_details.body_preview"
                    ),
                    active=bool(getattr(item, "active", False)),
                )
                for item in getattr(event, "jit_details", ())
            ]
            self.plan_history = [
                PlanHistoryView(
                    plan_id=_text(item.plan_id, field_name="plan_history.plan_id"),
                    version=int(item.version),
                    status=_text(item.status, field_name="plan_history.status"),
                    targets=_text(item.targets, field_name="plan_history.targets"),
                    updated_at=_text(
                        item.updated_at, field_name="plan_history.updated_at"
                    ),
                    feedback=_optional_text(
                        getattr(item, "feedback", None),
                        field_name="plan_history.feedback",
                    )
                    or "",
                )
                for item in getattr(event, "plan_history", ())
            ]
            meta = getattr(event, "checkpoint_meta", None)
            self.checkpoint_meta = (
                _optional_text(meta, field_name="checkpoint_meta") or ""
            )
            self.checkpoint_lines = [
                _text(line, field_name="checkpoint_lines")
                for line in getattr(event, "checkpoint_lines", ())
            ]
            self.learnings = [
                LearningView(
                    learning_id=_text(
                        item.learning_id, field_name="learnings.learning_id"
                    ),
                    category=_text(item.category, field_name="learnings.category"),
                    status=_text(item.status, field_name="learnings.status"),
                    hits=int(item.hits),
                    rule_line=_text(item.rule_line, field_name="learnings.rule_line"),
                )
                for item in getattr(event, "learnings", ())
            ]
            self.subagents = [
                SubagentView(
                    task_id=_text(item.task_id, field_name="subagents.task_id"),
                    agent=_text(item.agent, field_name="subagents.agent"),
                    mode=_text(item.mode, field_name="subagents.mode"),
                    status=_text(item.status, field_name="subagents.status"),
                    summary=_text(item.summary, field_name="subagents.summary"),
                )
                for item in getattr(event, "subagents", ())
            ]
            self.context_text = _text(event.context_text, field_name="context_text")
            self.usage_text = _text(event.usage_text, field_name="usage_text")
            self.pinned_tokens = event.pinned_tokens
            self.frozen_tokens = event.frozen_tokens
            self.window_tokens = event.window_tokens
            self.tool_schema_tokens = event.tool_schema_tokens
            self.tool_schema_count = event.tool_schema_count
            hash_full = getattr(event, "pinned_hash_full", None)
            if hash_full is not None:
                self.pinned_hash_full = _text(
                    hash_full, field_name="pinned_hash_full"
                )
            self.snapshot_received = True
            return self

        raise TypeError(f"unsupported cockpit event: {type(event).__name__}")


def reduce_event(state: CockpitState, event: object) -> CockpitState:
    """Apply one event to ``state`` and return the same reducer state."""
    return state.apply(event)


def reduce_events(
    state: CockpitState, events: list[object] | tuple[object, ...]
) -> CockpitState:
    for event in events:
        state.apply(event)
    return state
