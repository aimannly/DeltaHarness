"""Token awareness helpers (v0.4, FR-16..FR-20).

Everything here works on local estimates: the ~4 chars/token rule from
:mod:`delta_harness.ledger.capsule`.  Costs and token counts are always
labelled as estimates in rendered output.
"""

from __future__ import annotations

import json
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from statistics import median
from typing import Any

from delta_harness.ledger.capsule import Capsule, estimate_message_tokens

__all__ = [
    "CacheBreakAlarm",
    "CacheSample",
    "ContextBreakdown",
    "PreSendEstimator",
    "SECTION_FILES",
    "SECTION_HISTORY",
    "SECTION_LOGS",
    "SECTION_SYSTEM_PROMPT",
    "SECTION_TOOL_SCHEMAS",
    "TaskTokenSummary",
    "build_context_breakdown",
    "classify_tool",
]

SECTION_SYSTEM_PROMPT = "System prompt"
SECTION_TOOL_SCHEMAS = "Skema tool"
SECTION_FILES = "File"
SECTION_LOGS = "Log"
SECTION_HISTORY = "Riwayat"

SECTION_ORDER = (
    SECTION_SYSTEM_PROMPT,
    SECTION_TOOL_SCHEMAS,
    SECTION_FILES,
    SECTION_LOGS,
    SECTION_HISTORY,
)

_FILE_TOOLS = frozenset(
    {
        "read_file",
        "read_zoom",
        "ripgrep",
        "repo_map",
        "patch_symbol",
        "write_file",
        "replace_text",
        "rehydrate_ref",
        "glob",
        "list_dir",
        "delete_file",
    }
)
_LOG_TOOLS = frozenset({"shell", "inspect_receipt", "websearch", "webfetch"})


def classify_tool(name: str) -> str:
    """Map a tool name to a context source: ``file``, ``log`` or ``other``."""
    if name in _FILE_TOOLS:
        return "file"
    if name in _LOG_TOOLS:
        return "log"
    return "other"


@dataclass(frozen=True)
class ContextBreakdown:
    """Estimated token counts per context section (FR-16)."""

    sections: tuple[tuple[str, int], ...]
    total: int
    context_limit: int | None = None

    def tokens(self, name: str) -> int:
        for section_name, tokens in self.sections:
            if section_name == name:
                return int(tokens)
        return 0

    def to_dict(self) -> dict[str, int]:
        return {name: int(tokens) for name, tokens in self.sections}

    def render(self) -> str:
        lines = ["Rincian konteks (estimasi token):"]
        for name, tokens in self.sections:
            lines.append(f"- {name}: {int(tokens)} token")
        lines.append(f"Total: {int(self.total)} token (estimasi)")
        if self.context_limit is not None:
            lines.append(f"Batas konteks: {int(self.context_limit)} token")
        return "\n".join(lines)


def _frozen_section(message: Mapping[str, Any]) -> str:
    content = str(message.get("content") or "")
    if content.startswith("[Repo Map L0]"):
        return SECTION_FILES
    return SECTION_HISTORY


def _distribute_layer(
    layer: Any,
    classify: Callable[[Mapping[str, Any]], str],
    counts: dict[str, int],
) -> None:
    """Split one layer's authoritative token estimate across sections.

    ``Layer.token_estimate`` is the source of truth; any rounding difference
    between it and the per-message estimates is folded into history so the
    breakdown total always equals the capsule total.
    """
    target = int(getattr(layer, "token_estimate", 0) or 0)
    local: dict[str, int] = {}
    for message in getattr(layer, "messages", ()) or ():
        section = classify(message)
        local[section] = local.get(section, 0) + estimate_message_tokens(message)
    difference = target - sum(local.values())
    local[SECTION_HISTORY] = local.get(SECTION_HISTORY, 0) + difference
    for section, tokens in local.items():
        counts[section] = counts.get(section, 0) + tokens


def _estimate_tool_schema_tokens(
    tool_schemas: Sequence[Mapping[str, Any]] | None,
) -> int:
    """Estimate the serialized JSON schemas sent in the request ``tools``."""
    if tool_schemas is None:
        return 0
    serialized = json.dumps(list(tool_schemas))
    return max(1, (len(serialized) + 3) // 4)


def build_context_breakdown(
    capsule: Capsule,
    *,
    system_prompt: str,
    tool_schemas: Sequence[Mapping[str, Any]] | None = None,
    tool_categories: Mapping[str, str] | None = None,
    context_limit: int | None = None,
) -> ContextBreakdown:
    """Split the estimated request context into the FR-16 sections.

    The pinned prefix is one message containing version, model, system prompt
    and toolset digest, while the request also carries the full JSON tool
    schemas.  The system prompt and tool schemas are estimated separately;
    remaining pinned metadata is folded into history so the total equals the
    capsule total plus the serialized tool schemas.  Window tool results are
    classified by their originating tool; unknown results count as history.
    """
    categories = tool_categories or {}
    system_tokens = estimate_message_tokens(
        {"role": "system", "content": system_prompt}
    )
    pinned_tokens = int(capsule.pinned_prefix.token_estimate)
    pinned_overhead = max(0, pinned_tokens - system_tokens)
    tool_tokens = _estimate_tool_schema_tokens(tool_schemas)

    counts: dict[str, int] = {name: 0 for name in SECTION_ORDER}
    counts[SECTION_SYSTEM_PROMPT] += system_tokens
    counts[SECTION_TOOL_SCHEMAS] += tool_tokens
    counts[SECTION_HISTORY] += pinned_overhead

    _distribute_layer(capsule.frozen, _frozen_section, counts)

    def window_section(message: Mapping[str, Any]) -> str:
        if str(message.get("role") or "") == "tool":
            call_id = str(message.get("tool_call_id") or "")
            category = categories.get(call_id, "other")
            if category == "file":
                return SECTION_FILES
            if category == "log":
                return SECTION_LOGS
        return SECTION_HISTORY

    _distribute_layer(capsule.window, window_section, counts)

    total = sum(counts.values())
    return ContextBreakdown(
        sections=tuple((name, counts[name]) for name in SECTION_ORDER),
        total=total,
        context_limit=context_limit,
    )


@dataclass
class PreSendEstimator:
    """Warn when a request estimate exceeds the session median (FR-17)."""

    multiplier: float = 2.0
    _estimates: list[int] = field(default_factory=list)

    @property
    def estimates(self) -> tuple[int, ...]:
        return tuple(self._estimates)

    def record(self, estimate: int) -> None:
        value = int(estimate or 0)
        if value > 0:
            self._estimates.append(value)

    def median(self) -> float | None:
        if not self._estimates:
            return None
        return float(median(self._estimates))

    def check(self, estimate: int) -> str | None:
        """Record ``estimate`` and return a warning when it exceeds the median."""
        value = int(estimate or 0)
        if value <= 0:
            return None
        current_median = self.median()
        self.record(value)
        if current_median is None or current_median <= 0:
            return None
        if value > self.multiplier * current_median:
            return (
                f"Peringatan pra-kirim (estimasi): request ini {value} token "
                f"> {self.multiplier:g}x median sesi "
                f"({current_median:g} token)."
            )
        return None


@dataclass(frozen=True)
class CacheSample:
    cache_ratio: float
    prefix_hash: str
    expires_at: float | None = None


@dataclass
class CacheBreakAlarm:
    """Alarm when the cache-hit ratio drops by more than N points (FR-19)."""

    drop_points: float = 30.0
    _previous: CacheSample | None = field(default=None, init=False)

    def record(
        self,
        *,
        input_tokens: int | None,
        cached_tokens: int | None,
        prefix_hash: str,
        cache_write_tokens: int | None = 0,
        cache_status: str | None = None,
        expires_at: float | None = None,
        now: float | None = None,
    ) -> str | None:
        """Record one response and return an alarm on a >30 point drop.

        Drops caused by normal cache lifecycle events (caching disabled, TTL
        expiry, or a fresh cache write with zero read) are not reported as
        alarm floods; they only refresh the baseline sample.
        """
        input_value = int(input_tokens or 0)
        if input_value <= 0:
            return None
        status_value = str(cache_status or "").strip().lower()
        if status_value == "disabled":
            self._previous = None
            return None
        ratio = max(
            0.0, min(1.0, float(int(cached_tokens or 0)) / float(input_value))
        )
        previous = self._previous
        current_hash = str(prefix_hash)
        current_time = time.time() if now is None else float(now)
        self._previous = CacheSample(
            ratio,
            current_hash,
            float(expires_at) if expires_at is not None else None,
        )
        if previous is None:
            return None
        drop = (previous.cache_ratio - ratio) * 100.0
        if drop <= self.drop_points:
            return None
        # A drop after the previous cache entry's TTL elapsed is expected
        # (the provider evicted it), not a prefix-invalidation break.
        if previous.expires_at is not None and current_time > previous.expires_at:
            return None
        # A response that reports cache creation with no read is a fresh
        # write (often after expiry or a model switch); not a broken cache.
        if int(cache_write_tokens or 0) > 0 and int(cached_tokens or 0) <= 0:
            return None
        same = previous.prefix_hash == current_hash
        return (
            f"Alarm cache pecah: cache hit turun {drop:.1f} poin "
            f"({previous.cache_ratio * 100:.1f}% -> {ratio * 100:.1f}%). "
            f"Perbandingan hash prefix: {'sama' if same else 'berubah'} "
            f"({previous.prefix_hash[:12]} -> {current_hash[:12]})."
        )


@dataclass
class TaskTokenSummary:
    """Accumulated token sources for the current task (FR-20)."""

    sources: dict[str, int] = field(default_factory=dict)
    total: int = 0
    requests: int = 0

    def reset(self) -> None:
        self.sources.clear()
        self.total = 0
        self.requests = 0

    def add_request(
        self, breakdown: ContextBreakdown, *, output_tokens: int | None
    ) -> None:
        for name, tokens in breakdown.sections:
            self.sources[name] = self.sources.get(name, 0) + int(tokens)
        output = max(0, int(output_tokens or 0))
        self.sources["Output"] = self.sources.get("Output", 0) + output
        self.total += int(breakdown.total) + output
        self.requests += 1

    def top_sources(self, limit: int = 3) -> list[tuple[str, int]]:
        items = [(name, tokens) for name, tokens in self.sources.items() if tokens > 0]
        items.sort(key=lambda item: -item[1])
        return items[: max(1, int(limit))]

    def render(self) -> str:
        if self.requests == 0:
            return "Ringkasan tugas: belum ada request."
        lines = [
            f"Ringkasan tugas (estimasi token): Total: {self.total} token",
            "Sumber terbesar:",
        ]
        for name, tokens in self.top_sources(3):
            lines.append(f"- {name}: {tokens} token")
        return "\n".join(lines)
