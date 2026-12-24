"""Token awareness helpers (v0.4, FR-16..FR-20).

Everything here works on local estimates: the ~4 chars/token rule from
:mod:`delta_harness.ledger.capsule`.  Costs and token counts are always
labelled as estimates in rendered output.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from statistics import median
from typing import Any

from delta_harness.ledger.capsule import Capsule, estimate_message_tokens

__all__ = [
    "ContextBreakdown",
    "PreSendEstimator",
    "SECTION_FILES",
    "SECTION_HISTORY",
    "SECTION_LOGS",
    "SECTION_SYSTEM_PROMPT",
    "SECTION_TOOL_SCHEMAS",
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
    }
)
_LOG_TOOLS = frozenset({"shell", "inspect_receipt"})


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


def build_context_breakdown(
    capsule: Capsule,
    *,
    system_prompt: str,
    tool_schemas: Sequence[Mapping[str, Any]] | None = None,
    tool_categories: Mapping[str, str] | None = None,
    context_limit: int | None = None,
) -> ContextBreakdown:
    """Split a capsule into the FR-16 sections without changing its total.

    The pinned prefix is one message containing version, model, system prompt
    and toolset digest, so the system prompt is estimated on its own and the
    remainder is reported as tool-schema overhead.  Window tool results are
    classified by their originating tool; unknown results count as history.
    """
    categories = tool_categories or {}
    system_tokens = estimate_message_tokens(
        {"role": "system", "content": system_prompt}
    )
    pinned_tokens = int(capsule.pinned_prefix.token_estimate)
    tool_tokens = max(0, pinned_tokens - system_tokens)

    counts: dict[str, int] = {name: 0 for name in SECTION_ORDER}
    counts[SECTION_SYSTEM_PROMPT] += system_tokens
    counts[SECTION_TOOL_SCHEMAS] += tool_tokens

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
