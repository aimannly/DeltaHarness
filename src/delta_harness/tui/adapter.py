"""Event adapter between ``HarnessSession`` and the Delta Cockpit UI.

The functions in this module are the only place where session-side state is
turned into UI events.  Every dynamic text field is scrubbed through the
session's :class:`LocalTokenVault` before the event is created.  The
:class:`EventAdapter` callback is a thread-safe queue used by the worker
thread to hand events to the UI thread.
"""

from __future__ import annotations

import json
import queue
import re
from collections.abc import Mapping
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from delta_harness import onboarding
from delta_harness.compiler.vault import LocalTokenVault, ScrubbedText
from delta_harness.ledger import epoch as ledger_epoch
from delta_harness.tui import events as ev

__all__ = [
    "EventAdapter",
    "collect_inspector_snapshot",
    "extract_receipt_markers",
    "make_epoch_flush_event",
    "make_plan_event",
    "make_receipt_events",
    "make_report_event",
    "make_router_attempt_event",
    "make_session_info_event",
    "make_stream_delta_event",
    "make_stream_reset_event",
    "make_tool_call_event",
    "make_tool_result_event",
    "make_turn_result_event",
    "make_usage_event",
    "make_user_message_event",
    "make_warning_event",
]

_RECEIPT_LINE_RE = re.compile(r"\[(RCPT-\d+)\]")


def _scrub(vault: LocalTokenVault, value: Any) -> ScrubbedText:
    if isinstance(value, ScrubbedText):
        return value
    return vault.scrub(str(value))


_HEX_PREFIX_RE = re.compile(r"^[0-9a-fA-F]{8,}$")


def _allow_pinned_hash(vault: LocalTokenVault, value: str) -> None:
    """Keep the deterministic pinned-prefix hash visible (non-secret).

    The vault entropy heuristic would otherwise redact the 64-char SHA-256 to
    ``[SEC_01]`` and the context overlay would show that placeholder instead of
    the real 8-hex prefix hash.  Allowlist the exact deterministic hash (and its
    short prefix) before scrubbing it into a snapshot event.
    """
    text = str(value or "").strip()
    if not text or not _HEX_PREFIX_RE.fullmatch(text):
        return
    try:
        vault.allow_hash(text)
        if len(text) >= 8:
            vault.allow(text[:8])
    except Exception:
        pass


def _arguments_text(arguments: Any) -> str:
    if isinstance(arguments, str):
        return arguments
    try:
        return json.dumps(arguments, ensure_ascii=False, sort_keys=True)
    except (TypeError, ValueError):
        return str(arguments)


class EventAdapter:
    """Thread-safe queue: session hook thread -> UI pump thread."""

    def __init__(self) -> None:
        self._queue: queue.SimpleQueue[ev.UIEvent] = queue.SimpleQueue()

    def __call__(self, event: ev.UIEvent) -> None:
        self._queue.put(event)

    def drain(self, max_events: int | None = None) -> list[ev.UIEvent]:
        items: list[ev.UIEvent] = []
        while max_events is None or len(items) < max_events:
            try:
                items.append(self._queue.get_nowait())
            except queue.Empty:
                break
        return items

    def empty(self) -> bool:
        return bool(self._queue.empty())


def make_session_info_event(session: Any) -> ev.SessionInfoEvent:
    vault = session.vault
    provider_label: str = ""
    gateway_endpoint: str | None = None
    try:
        binding = getattr(session, "binding", None)
        provider_key = str(
            getattr(binding, "provider_key", "") or ""
        ).strip()
        base_url = str(getattr(binding, "base_url", "") or "").strip()
        config = getattr(session, "config", None)
        if not provider_key and isinstance(config, Mapping):
            gateway = config.get("gateway", {})
            if isinstance(gateway, Mapping) and gateway.get("base_url"):
                provider_label = "9router"
                base_url = str(gateway.get("base_url") or "").strip()
            elif isinstance(config.get("providers"), Mapping) and config.get(
                "providers"
            ):
                models = config.get("models")
                if isinstance(models, Mapping):
                    for role_name in ("executor", "planner"):
                        role_cfg = models.get(role_name)
                        if isinstance(role_cfg, Mapping):
                            candidate = str(
                                role_cfg.get("provider") or ""
                            ).strip()
                            if candidate:
                                provider_label = candidate
                                break
                if provider_label:
                    try:
                        from delta_harness.providers import resolve_provider

                        base_url = resolve_provider(
                            config, provider_label
                        ).base_url
                    except Exception:
                        base_url = ""
        else:
            provider_label = provider_key
        if base_url:
            gateway_endpoint = onboarding.url_host_display(base_url) or None
    except Exception:
        provider_label = ""
        gateway_endpoint = None
    return ev.SessionInfoEvent(
        session_id=_scrub(vault, session.session_id),
        model_id=_scrub(vault, session.active_model_id),
        lane=_scrub(vault, session.lane),
        role=_scrub(vault, getattr(session, "active_role", "executor")),
        context_limit=int(session.binding.context_limit),
        output_limit=int(session.binding.output_limit),
        gateway_endpoint=_scrub(vault, gateway_endpoint)
        if gateway_endpoint
        else None,
        provider=_scrub(vault, provider_label) if provider_label else None,
    )


def make_user_message_event(
    vault: LocalTokenVault, text: str | ScrubbedText, lane: str
) -> ev.UserMessageEvent:
    return ev.UserMessageEvent(text=_scrub(vault, text), lane=_scrub(vault, lane))


def make_stream_delta_event(
    vault: LocalTokenVault, text: str | ScrubbedText, lane: str
) -> ev.StreamDeltaEvent:
    return ev.StreamDeltaEvent(text=_scrub(vault, text), lane=_scrub(vault, lane))


def make_stream_reset_event(
    vault: LocalTokenVault,
    *,
    reason: str,
    cancelled_partial: bool,
    lane: str,
) -> ev.StreamResetEvent:
    return ev.StreamResetEvent(
        reason=_scrub(vault, reason),
        cancelled_partial=bool(cancelled_partial),
        lane=_scrub(vault, lane),
    )


def make_tool_call_event(
    vault: LocalTokenVault,
    *,
    call_id: str,
    tool_name: str,
    arguments: Any,
    lane: str,
) -> ev.ToolCallEvent:
    return ev.ToolCallEvent(
        call_id=_scrub(vault, call_id),
        tool_name=_scrub(vault, tool_name),
        arguments=_scrub(vault, _arguments_text(arguments)),
        lane=_scrub(vault, lane),
    )


def make_tool_result_event(
    vault: LocalTokenVault,
    *,
    call_id: str,
    tool_name: str,
    result_text: str | ScrubbedText,
    ok: bool,
    lane: str,
) -> ev.ToolResultEvent:
    return ev.ToolResultEvent(
        call_id=_scrub(vault, call_id),
        tool_name=_scrub(vault, tool_name),
        text=_scrub(vault, result_text),
        ok=bool(ok),
        lane=_scrub(vault, lane),
    )


def extract_receipt_markers(text: str) -> tuple[tuple[str, str], ...]:
    """Return ``(receipt_id, pointer)`` for every RCPT pointer in text.

    A pointer can span up to three lines (header, ``summary:``/``top_err:``,
    ``raw_bytes:``); the whole block is kept so the UI can show the compact
    receipt card with exit code, step summary and byte savings.
    """
    found: list[tuple[str, str]] = []
    seen: set[str] = set()
    lines = str(text or "").splitlines()
    for index, line in enumerate(lines):
        match = _RECEIPT_LINE_RE.search(line)
        if match is None:
            continue
        receipt_id = match.group(1)
        if receipt_id in seen:
            continue
        seen.add(receipt_id)
        block = [line.strip()]
        for follow in lines[index + 1 : index + 3]:
            stripped = follow.strip()
            lowered = stripped.lower()
            if stripped.startswith("[") and _RECEIPT_LINE_RE.search(stripped):
                break
            if lowered.startswith(("summary:", "top_err:", "raw_bytes:")):
                block.append(stripped)
            else:
                break
        found.append((receipt_id, "\n".join(block)))
    return tuple(found)


def make_receipt_events(
    vault: LocalTokenVault,
    *,
    tool_name: str,
    result_text: str | ScrubbedText,
    lane: str,
) -> tuple[ev.ReceiptEvent, ...]:
    text = result_text.text if isinstance(result_text, ScrubbedText) else str(result_text)
    return tuple(
        ev.ReceiptEvent(
            receipt_id=_scrub(vault, receipt_id),
            tool_name=_scrub(vault, tool_name),
            pointer=_scrub(vault, pointer),
            lane=_scrub(vault, lane),
        )
        for receipt_id, pointer in extract_receipt_markers(text)
    )


def make_warning_event(
    vault: LocalTokenVault,
    text: str | ScrubbedText,
    *,
    source: str = "guard",
    level: str = "warning",
    transient: bool = False,
) -> ev.WarningEvent:
    return ev.WarningEvent(
        text=_scrub(vault, text),
        source=str(source),
        level="error" if str(level).lower() == "error" else "warning",
        transient=bool(transient),
    )


def make_usage_event(
    vault: LocalTokenVault,
    session: Any,
    usage: Any | None,
) -> ev.UsageEvent:
    usage_status = str(
        getattr(usage, "usage_status", getattr(session.meter, "last_usage_status", "unknown"))
        or "unknown"
    )
    input_tokens = getattr(usage, "input_tokens", None) if usage is not None else None
    cached_tokens = getattr(usage, "cached_tokens", None) if usage is not None else None
    output_tokens = getattr(usage, "output_tokens", None) if usage is not None else None
    currency = "IDR"
    models_cfg = session.config.get("models", {}) if isinstance(session.config, Mapping) else {}
    if isinstance(models_cfg, Mapping):
        for role_name in ("executor", "planner"):
            role_cfg = models_cfg.get(role_name)
            if isinstance(role_cfg, Mapping) and role_cfg.get("id") == session.active_model_id:
                currency = str(role_cfg.get("currency") or "IDR")
                break
    meter = session.meter
    guard = session.guard
    cost_unknown = bool(meter.cost_unknown)
    session_cost = None if cost_unknown else float(meter.session_cost_idr)
    meter_lines = tuple(
        _scrub(vault, line) for line in meter.lines(usage) if str(line).strip() or line == ""
    )
    cache_status = getattr(
        usage,
        "cache_status",
        getattr(meter, "cache_status", "unknown"),
    ) if usage is not None else getattr(meter, "cache_status", "unknown")
    cache_ttl_seconds = (
        getattr(usage, "cache_ttl_seconds", getattr(meter, "cache_ttl_seconds", None))
        if usage is not None
        else getattr(meter, "cache_ttl_seconds", None)
    )
    cache_ttl_label = (
        getattr(usage, "cache_ttl_label", getattr(meter, "cache_ttl_label", None))
        if usage is not None
        else getattr(meter, "cache_ttl_label", None)
    )
    cache_ttl_api = (
        getattr(usage, "cache_ttl_api", getattr(meter, "cache_ttl_api", None))
        if usage is not None
        else getattr(meter, "cache_ttl_api", None)
    )
    cache_expires_at = (
        getattr(usage, "cache_expires_at", getattr(meter, "cache_expires_at", None))
        if usage is not None
        else getattr(meter, "cache_expires_at", None)
    )
    return ev.UsageEvent(
        model_id=_scrub(vault, session.active_model_id),
        lane=_scrub(vault, session.lane),
        usage_status=_scrub(vault, usage_status),
        input_tokens=input_tokens,
        cached_tokens=cached_tokens,
        output_tokens=output_tokens,
        context_limit=int(session.binding.context_limit),
        output_limit=int(session.binding.output_limit),
        turns_used=int(guard.turns_used),
        max_turns_per_task=int(guard.max_turns_per_task),
        task_budget_used=float(guard.task_budget_used),
        max_tokens_per_task=int(guard.max_tokens_per_task),
        session_cost_idr=session_cost,
        cost_unknown=cost_unknown,
        currency=_scrub(vault, currency),
        meter_lines=meter_lines,
        cache_status=_scrub(vault, cache_status or "unknown"),
        cache_ttl_seconds=cache_ttl_seconds,
        cache_ttl_label=(
            _scrub(vault, cache_ttl_label) if cache_ttl_label is not None else None
        ),
        cache_ttl_api=(
            _scrub(vault, cache_ttl_api) if cache_ttl_api is not None else None
        ),
        cache_expires_at=(
            float(cache_expires_at) if cache_expires_at is not None else None
        ),
        cache_free=(
            bool(meter.cache_is_free())
            if callable(getattr(meter, "cache_is_free", None))
            else False
        ),
    )


def make_epoch_flush_event(
    vault: LocalTokenVault,
    *,
    lane: str,
    from_epoch: int,
    to_epoch: int,
    reason: str,
    saved_tokens_est: int,
) -> ev.EpochFlushEvent:
    return ev.EpochFlushEvent(
        lane=_scrub(vault, lane),
        from_epoch=int(from_epoch),
        to_epoch=int(to_epoch),
        reason=_scrub(vault, reason),
        saved_tokens_est=int(saved_tokens_est),
    )


def make_router_attempt_event(
    vault: LocalTokenVault,
    attempt_event: Any,
    *,
    lane: str,
    line: str,
) -> ev.RouterAttemptEvent:
    kind = str(getattr(attempt_event, "kind", "retry") or "retry").lower()
    kind = "fallback" if kind == "fallback" else "retry"
    failed = getattr(attempt_event, "failed_model_id", None)
    try:
        attempt_number = int(getattr(attempt_event, "attempt", 0) or 0)
    except (TypeError, ValueError):
        attempt_number = 0
    return ev.RouterAttemptEvent(
        kind=_scrub(vault, kind),
        attempt=attempt_number,
        model_id=_scrub(vault, getattr(attempt_event, "model_id", "") or ""),
        failed_model_id=_scrub(vault, failed) if failed else None,
        reason=_scrub(vault, getattr(attempt_event, "reason", "") or ""),
        line=_scrub(vault, line),
        lane=_scrub(vault, lane),
    )


def make_turn_result_event(
    vault: LocalTokenVault,
    *,
    text: str | ScrubbedText,
    streamed: bool,
    failed: bool,
    lane: str,
) -> ev.TurnResultEvent:
    return ev.TurnResultEvent(
        text=_scrub(vault, text),
        streamed=bool(streamed),
        failed=bool(failed),
        lane=_scrub(vault, lane),
    )


def make_plan_event(
    vault: LocalTokenVault,
    plan: Mapping[str, Any],
    *,
    require_plan_approval: bool = True,
) -> ev.PlanEvent:
    status = str(plan.get("status") or "draft")
    raw_targets = plan.get("target_files") or ()
    if not isinstance(raw_targets, (list, tuple)):
        raw_targets = ()
    try:
        version = int(plan.get("version") or 1)
    except (TypeError, ValueError):
        version = 1
    try:
        token_estimate = int(plan.get("token_estimate") or 0)
    except (TypeError, ValueError):
        token_estimate = 0
    return ev.PlanEvent(
        plan_id=_scrub(vault, plan.get("plan_id") or "PLAN-00"),
        version=version,
        status=_scrub(vault, status),
        plan_markdown=_scrub(vault, plan.get("plan_markdown") or ""),
        target_files=tuple(
            _scrub(vault, str(item)) for item in raw_targets if str(item).strip()
        ),
        token_estimate=token_estimate,
        awaiting_approval=status == "draft" and bool(require_plan_approval),
        require_plan_approval=bool(require_plan_approval),
    )


def make_report_event(
    vault: LocalTokenVault,
    *,
    title: str,
    text: str | ScrubbedText,
    kind: str = "report",
) -> ev.ReportEvent:
    safe_kind = (
        kind
        if kind in {"report", "context", "usage", "model", "mode", "effort"}
        else "report"
    )
    return ev.ReportEvent(
        title=_scrub(vault, title),
        text=_scrub(vault, text),
        kind=safe_kind,
    )


def collect_inspector_snapshot(session: Any) -> ev.InspectionSnapshotEvent:
    """Build one read-only inspector snapshot on the session worker thread."""
    vault = session.vault
    conn = session.conn
    lane = session.lane
    current_epoch = ledger_epoch.get_current_epoch(conn, session.session_id, lane)
    context_limit = int(session.binding.context_limit)
    output_limit = int(session.binding.output_limit)
    threshold = max(
        0, context_limit - output_limit - int(session.safety_margin_tokens)
    )
    try:
        capsule = ledger_epoch.assemble_capsule(
            conn,
            session.session_id,
            lane,
            current_epoch,
            vault,
            session.system_prompt,
            session.active_model_id,
            session.toolset_digest,
            context_limit,
            output_limit,
            safety_margin=session.safety_margin_tokens,
        )
        pinned = f"Pinned {int(capsule.pinned_prefix.token_estimate)} tok"
        frozen = (
            f"Frozen {int(capsule.frozen.token_estimate)} tok | epoch {current_epoch}"
        )
        window = (
            f"Window {int(capsule.window.token_estimate)} tok | "
            f"total {int(capsule.total_tokens)}/{context_limit}"
        )
        pinned_hash = str(capsule.pinned_prefix_hash)[:12]
        capsule_total = int(capsule.total_tokens)
        pinned_tokens = int(capsule.pinned_prefix.token_estimate)
        frozen_tokens = int(capsule.frozen.token_estimate)
        window_tokens = int(capsule.window.token_estimate)
        pinned_hash_full = str(capsule.pinned_prefix_hash)
    except Exception as exc:  # pragma: no cover - defensive UI snapshot
        pinned = "Pinned tidak tersedia"
        frozen = f"Frozen tidak tersedia: {type(exc).__name__}"
        window = "Window tidak tersedia"
        pinned_hash = ""
        capsule_total = 0
        pinned_tokens = None
        frozen_tokens = None
        window_tokens = None
        pinned_hash_full = ""

    tool_schema_tokens: int | None = None
    tool_schema_count: int | None = None
    try:
        schemas = list(getattr(session, "tool_schemas", ()) or ())
        tool_schema_count = len(schemas)
        tool_schema_tokens = (
            0
            if not schemas
            else max(1, (len(json.dumps(schemas)) + 3) // 4)
        )
    except Exception:
        tool_schema_tokens = None
        tool_schema_count = None
    # The inspector total and the status bar must show the same request
    # context total: the 3-layer capsule plus the serialized tool schemas
    # that are actually sent with every request (same as /context).
    total_tokens = int(capsule_total or 0) + int(tool_schema_tokens or 0)
    if window_tokens is not None and pinned_tokens is not None:
        window = (
            f"Window {int(window_tokens)} tok | total {total_tokens}/{context_limit}"
        )

    try:
        budget_lines = tuple(
            _scrub(vault, line) for line in session.meter.lines()
        )
    except Exception:
        budget_lines = ()

    file_rows: list[ev.FileLedgerRow] = []
    ref_rows: list[ev.RefDetail] = []
    try:
        rows = conn.execute(
            "SELECT fr.canonical_path, fl.visible_line_ranges, fl.zoom_level, "
            "fr.file_id, fl.content_sha256, fl.rehydrate_count, "
            "fl.in_active_context, fl.last_seen_epoch, fl.promote_pending "
            "FROM file_ledger fl JOIN file_registry fr "
            "ON fr.session_id = fl.session_id AND fr.file_id = fl.file_id "
            "WHERE fl.session_id = ? AND fl.lane = ? "
            "ORDER BY fr.canonical_path ASC LIMIT 50",
            (session.session_id, lane),
        ).fetchall()
        for row in rows:
            hash_short = str(row[4] or "")[:12]
            rehydrate_count = int(row[5] or 0)
            in_active = bool(row[6]) if row[6] is not None else True
            last_seen = int(row[7] or 0)
            promote_pending = bool(row[8]) if row[8] is not None else False
            file_rows.append(
                ev.FileLedgerRow(
                    path=_scrub(vault, row[0]),
                    visible_ranges=_scrub(vault, row[1]),
                    zoom_level=_scrub(vault, row[2]),
                    file_id=_scrub(vault, str(row[3] or "")),
                    hash_short=_scrub(vault, hash_short),
                    rehydrate_count=rehydrate_count,
                    in_active_context=in_active,
                    last_seen_epoch=last_seen,
                )
            )
            ref_rows.append(
                ev.RefDetail(
                    file_id=_scrub(vault, str(row[3] or "")),
                    path=_scrub(vault, row[0]),
                    visible_ranges=_scrub(vault, row[1]),
                    hash_short=_scrub(vault, hash_short),
                    rehydrate_count=rehydrate_count,
                    promote_pending=promote_pending,
                    last_seen_epoch=last_seen,
                )
            )
    except Exception:
        file_rows = []
        ref_rows = []

    jit_lines: list[ScrubbedText] = []
    jit_details: list[ev.JitRuleDetail] = []
    try:
        active_ids = sorted(session._active_jit_card_ids())
    except Exception:
        active_ids = []
    active_id_set = set(active_ids)
    try:
        cards = list(getattr(session.jit_store, "cards", ()) or ())
    except Exception:
        cards = []
    total_cards = len(cards)
    header = f"aktif {len(active_ids)} / tersedia {total_cards}"
    jit_lines.append(_scrub(vault, header))
    for card_id in active_ids[:12]:
        jit_lines.append(_scrub(vault, card_id))
    if not active_ids:
        jit_lines.append(_scrub(vault, "(belum ada rule aktif)"))
    for card in cards[:40]:
        try:
            card_id = str(getattr(card, "card_id", "") or "")
            body_lines = str(getattr(card, "body", "") or "").splitlines()
            preview = "\n".join(body_lines[:3])
            if len(preview) > 240:
                preview = preview[:240] + " ..."
            jit_details.append(
                ev.JitRuleDetail(
                    card_id=_scrub(vault, card_id),
                    source=_scrub(vault, getattr(card, "source", "") or ""),
                    title=_scrub(vault, getattr(card, "title", "") or ""),
                    risk_level=_scrub(
                        vault, getattr(card, "risk_level", "medium") or "medium"
                    ),
                    body_preview=_scrub(vault, preview),
                    active=card_id in active_id_set,
                )
            )
        except Exception:
            continue

    receipts: list[ScrubbedText] = []
    receipt_details: list[ev.ReceiptDetail] = []
    try:
        rows = conn.execute(
            "SELECT receipt_id, tool_name, exit_code, command_or_target, "
            "summary_pointer, top_error, raw_bytes, compiled_bytes, "
            "artifact_scrubbed, created_at, lane, epoch_number "
            "FROM action_receipts WHERE session_id = ? "
            "ORDER BY receipt_id DESC LIMIT 10",
            (session.session_id,),
        ).fetchall()
        for row in rows:
            receipt_id = str(row[0] or "")
            pointer_full = str(row[4] or "")
            pointer_head = (
                pointer_full.splitlines()[0] if pointer_full else ""
            )
            receipts.append(
                _scrub(vault, f"{receipt_id} {pointer_head}".strip())
            )
            exit_code = "n/a" if row[2] is None else str(row[2])
            header_line = (
                f"{receipt_id} · {row[1] or '-'} · exit {exit_code} · "
                f"{row[10] or '-'} · epoch {int(row[11] or 0)}"
            )
            raw_bytes = int(row[6] or 0)
            compiled_bytes = int(row[7] or 0)
            artifact = str(row[8] or "")
            artifact_lines = artifact.splitlines()
            preview = "\n".join(artifact_lines[:8])
            if len(artifact_lines) > 8 or len(preview) > 800:
                preview = preview[:800] + "\n... [dipotong]"
            receipt_details.append(
                ev.ReceiptDetail(
                    receipt_id=_scrub(vault, receipt_id),
                    tool_name=_scrub(vault, str(row[1] or "")),
                    header=_scrub(vault, header_line),
                    pointer=_scrub(vault, pointer_full),
                    command=_scrub(vault, str(row[3] or "")),
                    bytes_info=_scrub(
                        vault,
                        f"raw {raw_bytes:,}B → tier0 {compiled_bytes:,}B",
                    ),
                    created_at=_scrub(vault, str(row[9] or "")),
                    top_error=_scrub(vault, row[5])
                    if row[5]
                    else None,
                    artifact_preview=_scrub(vault, preview) if preview else None,
                )
            )
    except Exception:
        receipts = []
        receipt_details = []

    plan_history: list[ev.PlanHistoryRow] = []
    try:
        rows = conn.execute(
            "SELECT plan_id, version, status, target_files_json, "
            "token_estimate, user_feedback_scrubbed, updated_at "
            "FROM plan_artifacts WHERE session_id = ? "
            "ORDER BY plan_id DESC, version DESC LIMIT 20",
            (session.session_id,),
        ).fetchall()
        for row in rows:
            raw_targets = str(row[3] or "[]")
            try:
                parsed_targets = json.loads(raw_targets)
            except (TypeError, ValueError):
                parsed_targets = []
            if isinstance(parsed_targets, list):
                targets_text = ", ".join(str(item) for item in parsed_targets)
            else:
                targets_text = ""
            plan_history.append(
                ev.PlanHistoryRow(
                    plan_id=_scrub(vault, str(row[0] or "")),
                    version=int(row[1] or 1),
                    status=_scrub(vault, str(row[2] or "")),
                    targets=_scrub(vault, targets_text),
                    updated_at=_scrub(vault, str(row[6] or "")),
                    feedback=_scrub(vault, row[5]) if row[5] else None,
                )
            )
    except Exception:
        plan_history = []

    checkpoint_meta: ScrubbedText | None = None
    checkpoint_lines: list[ScrubbedText] = []
    try:
        config = getattr(session, "config", {}) or {}
        memory_cfg = config.get("memory", {}) if isinstance(config, Mapping) else {}
        filename = str(
            (memory_cfg or {}).get("checkpoint_file", "AGENTS_CHECKPOINT.md")
            if isinstance(memory_cfg, Mapping)
            else "AGENTS_CHECKPOINT.md"
        )
        workspace = getattr(session, "workspace", None)
        if workspace is not None:
            root = Path(workspace).resolve()
            relative = Path(filename)
            if relative.is_absolute() or ".." in relative.parts:
                candidate = None
            else:
                candidate = root / relative
            safe_name = vault.scrub(filename).text
            if candidate is not None and candidate.is_file():
                stat = candidate.stat()
                updated = datetime.fromtimestamp(
                    stat.st_mtime, tz=timezone.utc
                ).strftime("%Y-%m-%dT%H:%M:%SZ")
                checkpoint_meta = _scrub(
                    vault,
                    f"{safe_name} · {stat.st_size}B · {updated}",
                )
                text = candidate.read_text(
                    encoding="utf-8", errors="replace"
                )
                lines = text.splitlines()[:60]
                checkpoint_lines = [
                    _scrub(vault, line[:400]) for line in lines
                ]
            else:
                checkpoint_meta = _scrub(vault, f"{safe_name} (belum ada)")
    except Exception:
        checkpoint_meta = None
        checkpoint_lines = []

    learnings: list[ev.LearningRow] = []
    try:
        rows = conn.execute(
            "SELECT learning_id, category, tier_status, hits, "
            "rule_line_scrubbed FROM agent_learnings "
            "ORDER BY hits DESC, last_hit_at DESC LIMIT 30"
        ).fetchall()
        for row in rows:
            learnings.append(
                ev.LearningRow(
                    learning_id=_scrub(vault, str(row[0] or "")),
                    category=_scrub(vault, str(row[1] or "")),
                    status=_scrub(vault, str(row[2] or "")),
                    hits=int(row[3] or 0),
                    rule_line=_scrub(vault, str(row[4] or "")),
                )
            )
    except Exception:
        learnings = []

    subagents: list[ev.SubagentRow] = []
    try:
        rows = conn.execute(
            "SELECT task_id, assigned_agent, mode, status, "
            "input_spec_json, output_payload_json, error_message, created_at "
            "FROM agent_tasks WHERE session_id = ? "
            "ORDER BY created_at DESC, task_id DESC LIMIT 20",
            (session.session_id,),
        ).fetchall()
        for row in rows:
            summary = str(row[5] or "") or str(row[6] or "") or str(row[4] or "")
            summary = " ".join(summary.split())
            if len(summary) > 180:
                summary = summary[:180] + " ..."
            subagents.append(
                ev.SubagentRow(
                    task_id=_scrub(vault, str(row[0] or "")),
                    agent=_scrub(vault, str(row[1] or "")),
                    mode=_scrub(vault, str(row[2] or "")),
                    status=_scrub(vault, str(row[3] or "")),
                    summary=_scrub(vault, summary or "-"),
                )
            )
    except Exception:
        subagents = []

    try:
        context_text = _scrub(vault, session.render_context())
    except Exception as exc:
        context_text = _scrub(vault, f"Context error: {exc}")
    try:
        usage_text = _scrub(vault, session.render_usage(1))
    except (ValueError, FileNotFoundError) as exc:
        usage_text = _scrub(vault, f"Usage: {exc}")
    except Exception as exc:
        usage_text = _scrub(vault, f"Usage error: {exc}")

    # The pinned-prefix hash is a deterministic internal SHA-256, never a
    # user secret.  Allowlist it before scrubbing so the UI keeps the real
    # 8-hex prefix instead of showing a [SEC_XX] placeholder.
    _allow_pinned_hash(vault, pinned_hash)
    _allow_pinned_hash(vault, pinned_hash_full)

    return ev.InspectionSnapshotEvent(
        capsule_pinned=_scrub(vault, pinned),
        capsule_frozen=_scrub(vault, frozen),
        capsule_window=_scrub(vault, window),
        pinned_hash=_scrub(vault, pinned_hash),
        epoch_number=int(current_epoch),
        context_limit=context_limit,
        fence_tokens=threshold,
        total_tokens=total_tokens,
        budget_lines=budget_lines,
        file_ledger=tuple(file_rows),
        jit_rules=tuple(jit_lines),
        receipts=tuple(receipts),
        context_text=context_text,
        usage_text=usage_text,
        pinned_tokens=pinned_tokens,
        frozen_tokens=frozen_tokens,
        window_tokens=window_tokens,
        pinned_hash_full=_scrub(vault, pinned_hash_full)
        if pinned_hash_full
        else None,
        tool_schema_tokens=tool_schema_tokens,
        tool_schema_count=tool_schema_count,
        receipt_details=tuple(receipt_details),
        ref_details=tuple(ref_rows),
        jit_details=tuple(jit_details),
        plan_history=tuple(plan_history),
        checkpoint_meta=checkpoint_meta,
        checkpoint_lines=tuple(checkpoint_lines),
        learnings=tuple(learnings),
        subagents=tuple(subagents),
    )
