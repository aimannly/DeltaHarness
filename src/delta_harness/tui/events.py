"""Scrubbed event model between ``HarnessSession`` and the Delta Cockpit UI.

Every dynamic text field in these events is a :class:`ScrubbedText`.  The
headless reducer rejects raw strings so secrets can never enter UI state or
widgets from a mis-wired event source.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Union

from delta_harness.compiler.vault import ScrubbedText

__all__ = [
    "BusyEvent",
    "EpochFlushEvent",
    "FileLedgerRow",
    "InspectionSnapshotEvent",
    "JitRuleDetail",
    "LearningRow",
    "PlanEvent",
    "PlanHistoryRow",
    "ReceiptDetail",
    "ReceiptEvent",
    "RefDetail",
    "ReportEvent",
    "RouterAttemptEvent",
    "SessionInfoEvent",
    "StartupErrorEvent",
    "StreamDeltaEvent",
    "StreamResetEvent",
    "SubagentRow",
    "ToolCallEvent",
    "ToolResultEvent",
    "TurnResultEvent",
    "UIEvent",
    "UsageEvent",
    "UserMessageEvent",
    "WarningEvent",
]


@dataclass(frozen=True)
class SessionInfoEvent:
    session_id: ScrubbedText
    model_id: ScrubbedText
    lane: ScrubbedText
    role: ScrubbedText
    context_limit: int
    output_limit: int
    gateway_endpoint: ScrubbedText | None = None
    provider: ScrubbedText | None = None


@dataclass(frozen=True)
class UserMessageEvent:
    text: ScrubbedText
    lane: ScrubbedText


@dataclass(frozen=True)
class StartupErrorEvent:
    text: ScrubbedText


@dataclass(frozen=True)
class StreamDeltaEvent:
    text: ScrubbedText
    lane: ScrubbedText


@dataclass(frozen=True)
class StreamResetEvent:
    reason: ScrubbedText
    cancelled_partial: bool
    lane: ScrubbedText


@dataclass(frozen=True)
class ToolCallEvent:
    call_id: ScrubbedText
    tool_name: ScrubbedText
    arguments: ScrubbedText
    lane: ScrubbedText


@dataclass(frozen=True)
class ToolResultEvent:
    call_id: ScrubbedText
    tool_name: ScrubbedText
    text: ScrubbedText
    ok: bool
    lane: ScrubbedText


@dataclass(frozen=True)
class ReceiptEvent:
    receipt_id: ScrubbedText
    tool_name: ScrubbedText
    pointer: ScrubbedText
    lane: ScrubbedText


@dataclass(frozen=True)
class WarningEvent:
    text: ScrubbedText
    source: str = "guard"
    level: str = "warning"
    transient: bool = False


@dataclass(frozen=True)
class UsageEvent:
    model_id: ScrubbedText
    lane: ScrubbedText
    usage_status: ScrubbedText
    input_tokens: int | None
    cached_tokens: int | None
    output_tokens: int | None
    context_limit: int
    output_limit: int
    turns_used: int
    max_turns_per_task: int
    task_budget_used: float
    max_tokens_per_task: int
    session_cost_idr: float | None
    cost_unknown: bool
    currency: ScrubbedText
    meter_lines: tuple[ScrubbedText, ...] = ()
    cache_status: ScrubbedText | None = None
    cache_ttl_seconds: int | None = None
    cache_ttl_label: ScrubbedText | None = None
    cache_ttl_api: ScrubbedText | None = None
    cache_expires_at: float | None = None
    cache_free: bool = False


@dataclass(frozen=True)
class EpochFlushEvent:
    lane: ScrubbedText
    from_epoch: int
    to_epoch: int
    reason: ScrubbedText
    saved_tokens_est: int = 0


@dataclass(frozen=True)
class RouterAttemptEvent:
    kind: ScrubbedText
    attempt: int
    model_id: ScrubbedText
    failed_model_id: ScrubbedText | None
    reason: ScrubbedText
    line: ScrubbedText
    lane: ScrubbedText


@dataclass(frozen=True)
class TurnResultEvent:
    text: ScrubbedText
    streamed: bool
    failed: bool
    lane: ScrubbedText


@dataclass(frozen=True)
class BusyEvent:
    busy: bool
    task_id: ScrubbedText | None = None


@dataclass(frozen=True)
class PlanEvent:
    plan_id: ScrubbedText
    version: int
    status: ScrubbedText
    plan_markdown: ScrubbedText
    target_files: tuple[ScrubbedText, ...] = ()
    token_estimate: int = 0
    awaiting_approval: bool = False
    require_plan_approval: bool = True


@dataclass(frozen=True)
class ReportEvent:
    title: ScrubbedText
    text: ScrubbedText
    kind: str = "report"


@dataclass(frozen=True)
class FileLedgerRow:
    path: ScrubbedText
    visible_ranges: ScrubbedText
    zoom_level: ScrubbedText
    file_id: ScrubbedText | None = None
    hash_short: ScrubbedText | None = None
    rehydrate_count: int = 0
    in_active_context: bool = True
    last_seen_epoch: int = 0


@dataclass(frozen=True)
class ReceiptDetail:
    receipt_id: ScrubbedText
    tool_name: ScrubbedText
    header: ScrubbedText
    pointer: ScrubbedText
    command: ScrubbedText
    bytes_info: ScrubbedText
    created_at: ScrubbedText
    top_error: ScrubbedText | None = None
    artifact_preview: ScrubbedText | None = None


@dataclass(frozen=True)
class RefDetail:
    file_id: ScrubbedText
    path: ScrubbedText
    visible_ranges: ScrubbedText
    hash_short: ScrubbedText
    rehydrate_count: int = 0
    promote_pending: bool = False
    last_seen_epoch: int = 0


@dataclass(frozen=True)
class JitRuleDetail:
    card_id: ScrubbedText
    source: ScrubbedText
    title: ScrubbedText
    risk_level: ScrubbedText
    body_preview: ScrubbedText
    active: bool = False


@dataclass(frozen=True)
class PlanHistoryRow:
    plan_id: ScrubbedText
    version: int
    status: ScrubbedText
    targets: ScrubbedText
    updated_at: ScrubbedText
    feedback: ScrubbedText | None = None


@dataclass(frozen=True)
class LearningRow:
    learning_id: ScrubbedText
    category: ScrubbedText
    status: ScrubbedText
    hits: int
    rule_line: ScrubbedText


@dataclass(frozen=True)
class SubagentRow:
    task_id: ScrubbedText
    agent: ScrubbedText
    mode: ScrubbedText
    status: ScrubbedText
    summary: ScrubbedText


@dataclass(frozen=True)
class InspectionSnapshotEvent:
    capsule_pinned: ScrubbedText
    capsule_frozen: ScrubbedText
    capsule_window: ScrubbedText
    pinned_hash: ScrubbedText
    epoch_number: int
    context_limit: int
    fence_tokens: int
    total_tokens: int
    budget_lines: tuple[ScrubbedText, ...]
    file_ledger: tuple[FileLedgerRow, ...]
    jit_rules: tuple[ScrubbedText, ...]
    receipts: tuple[ScrubbedText, ...]
    context_text: ScrubbedText
    usage_text: ScrubbedText
    pinned_tokens: int | None = None
    frozen_tokens: int | None = None
    window_tokens: int | None = None
    pinned_hash_full: ScrubbedText | None = None
    tool_schema_tokens: int | None = None
    tool_schema_count: int | None = None
    receipt_details: tuple[ReceiptDetail, ...] = ()
    ref_details: tuple[RefDetail, ...] = ()
    jit_details: tuple[JitRuleDetail, ...] = ()
    plan_history: tuple[PlanHistoryRow, ...] = ()
    checkpoint_meta: ScrubbedText | None = None
    checkpoint_lines: tuple[ScrubbedText, ...] = ()
    learnings: tuple[LearningRow, ...] = ()
    subagents: tuple[SubagentRow, ...] = ()


UIEvent = Union[
    SessionInfoEvent,
    StartupErrorEvent,
    UserMessageEvent,
    StreamDeltaEvent,
    StreamResetEvent,
    ToolCallEvent,
    ToolResultEvent,
    ReceiptEvent,
    WarningEvent,
    UsageEvent,
    EpochFlushEvent,
    RouterAttemptEvent,
    TurnResultEvent,
    BusyEvent,
    PlanEvent,
    ReportEvent,
    InspectionSnapshotEvent,
]
