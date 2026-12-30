"""Unified 3-in-1 execution mode catalog and toolset isolation (FR-21)."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from typing import Any

from delta_harness.tools.schemas import (
    LOCKED_TOOL_NAMES,
    inspect_receipt_schema,
    rehydrate_ref_schema,
    tool_schemas,
)

__all__ = [
    "CODING_TOOL_NAMES",
    "MODE_DESCRIPTIONS",
    "MODE_NAMES",
    "MULTI_AGENT_TOOL_NAMES",
    "WORKFLOW_TOOL_NAMES",
    "ModeError",
    "ModeUnavailableError",
    "mode_system_prompt",
    "mode_tool_names",
    "mode_tool_schemas",
    "multi_agent_runtime_ready",
    "multi_agent_unavailable_message",
    "normalize_mode",
]

MODE_NAMES: tuple[str, ...] = ("coding", "workflow", "multi-agent")

CODING_TOOL_NAMES: tuple[str, ...] = LOCKED_TOOL_NAMES

WORKFLOW_TOOL_NAMES: tuple[str, ...] = (
    "http_request",
    "transform_json",
    "inspect_receipt",
    "rehydrate_ref",
)

MULTI_AGENT_TOOL_NAMES: tuple[str, ...] = (
    "spawn_subagent",
    "blackboard_read",
    "blackboard_write",
    "merge_artifacts",
    "inspect_receipt",
    "rehydrate_ref",
)

MODE_DESCRIPTIONS: dict[str, str] = {
    "coding": (
        "interaktif: eksplorasi kode, edit, dan verifikasi dengan toolset terkunci"
    ),
    "workflow": "otomasi bertahap headless dengan validasi JSON ketat per langkah",
    "multi-agent": "orchestrator: delegasi subagent dan koordinasi artefak",
}

_MODE_ALIASES = {
    "coding": "coding",
    "workflow": "workflow",
    "multi-agent": "multi-agent",
    "multi_agent": "multi-agent",
    "multiagent": "multi-agent",
}


class ModeError(ValueError):
    """Raised when an execution mode name is unknown or invalid."""


class ModeUnavailableError(RuntimeError):
    """Raised when a known mode cannot run yet (fail closed)."""


def multi_agent_runtime_ready() -> bool:
    """Return whether multi-agent tools have real executors (FR-23)."""
    # FR-23 executors (spawn_subagent/blackboard_*/merge_artifacts) and the
    # SHA-256 file mutex lock are implemented in ``delta_harness.multi_agent``.
    return True


def multi_agent_unavailable_message() -> str:
    return (
        "Mode multi-agent nonaktif: tool multi-agent "
        "(spawn_subagent/blackboard_read/blackboard_write/merge_artifacts) "
        "belum memiliki executor (FR-23)."
    )


def normalize_mode(value: str | None) -> str:
    """Normalize a user/config mode name to a canonical mode id."""
    raw = str(value or "").strip().lower().replace(" ", "-")
    normalized = _MODE_ALIASES.get(raw)
    if normalized is None:
        raise ModeError(
            f"mode tidak dikenal: {value!r}; pilihan: {', '.join(MODE_NAMES)}"
        )
    return normalized


def _extra_tool_schema(name: str) -> dict[str, Any]:
    """Return the function schema for a non-coding mode tool."""
    if name == "http_request":
        return {
            "name": "http_request",
            "description": (
                "Perform an allowlisted HTTP request from a workflow step. "
                "Requires the OS sandbox and network allowlist runtime."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "method": {
                        "type": "string",
                        "enum": ["GET", "POST", "PUT", "PATCH", "DELETE"],
                    },
                    "url": {"type": "string"},
                    "headers": {"type": "object"},
                    "body": {},
                    "timeout_sec": {
                        "type": "integer",
                        "minimum": 1,
                        "maximum": 120,
                    },
                },
                "required": ["method", "url"],
                "additionalProperties": False,
            },
        }
    if name == "transform_json":
        return {
            "name": "transform_json",
            "description": (
                "Transform a JSON value deterministically for the current "
                "workflow step without side effects."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "data": {},
                    "operation": {
                        "type": "string",
                        "enum": ["select", "map", "filter", "pretty", "validate"],
                    },
                    "expression": {"type": "string"},
                },
                "required": ["data", "operation"],
                "additionalProperties": False,
            },
        }
    if name == "spawn_subagent":
        return {
            "name": "spawn_subagent",
            "description": (
                "Delegate a scoped task to a worker subagent. The worker runs "
                "in an isolated context, may write only inside its workspace "
                "sandbox, and returns a handoff artifact for the Supervisor."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "task": {"type": "string"},
                    "agent": {"type": "string"},
                    "context": {"type": "object"},
                },
                "required": ["task"],
                "additionalProperties": False,
            },
        }
    if name == "blackboard_read":
        return {
            "name": "blackboard_read",
            "description": "Read a shared key from the multi-agent blackboard.",
            "parameters": {
                "type": "object",
                "properties": {"key": {"type": "string"}},
                "required": ["key"],
                "additionalProperties": False,
            },
        }
    if name == "blackboard_write":
        return {
            "name": "blackboard_write",
            "description": "Write a shared key to the multi-agent blackboard.",
            "parameters": {
                "type": "object",
                "properties": {
                    "key": {"type": "string"},
                    "value": {},
                    "expected_version": {"type": "integer"},
                },
                "required": ["key", "value"],
                "additionalProperties": False,
            },
        }
    if name == "merge_artifacts":
        return {
            "name": "merge_artifacts",
            "description": (
                "Merge a completed worker subagent's artifacts into the main "
                "workspace. Only the Supervisor may call this; conflicting "
                "worker edits are rejected."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "task_id": {"type": "string"},
                    "strategy": {"type": "string"},
                },
                "required": ["task_id"],
                "additionalProperties": False,
            },
        }
    if name == "inspect_receipt":
        return inspect_receipt_schema()
    if name == "rehydrate_ref":
        return rehydrate_ref_schema()
    raise ModeError(f"tool mode tidak dikenal: {name!r}")


def mode_tool_names(mode: str) -> tuple[str, ...]:
    normalized = normalize_mode(mode)
    if normalized == "coding":
        return CODING_TOOL_NAMES
    if normalized == "workflow":
        return WORKFLOW_TOOL_NAMES
    return MULTI_AGENT_TOOL_NAMES


def mode_tool_schemas(
    mode: str,
    denied: Iterable[str] | None = None,
) -> list[dict[str, Any]]:
    """Return the mode's isolated OpenAI tool schemas in stable order.

    ``runtime.denied_tools`` always filters the visible schemas; a tool from a
    previous mode is never exposed after switching modes.
    """
    normalized = normalize_mode(mode)
    denied_names = {str(name) for name in (denied or ())}
    if normalized == "coding":
        by_name = {
            str(schema.get("function", {}).get("name") or ""): schema
            for schema in tool_schemas()
        }
        return [
            by_name[name]
            for name in CODING_TOOL_NAMES
            if name not in denied_names and name in by_name
        ]
    names = (
        WORKFLOW_TOOL_NAMES
        if normalized == "workflow"
        else MULTI_AGENT_TOOL_NAMES
    )
    return [
        {"type": "function", "function": _extra_tool_schema(name)}
        for name in names
        if name not in denied_names
    ]


def mode_system_prompt(
    mode: str,
    visible_tool_names: Sequence[str],
    lane: str = "executor",
) -> str:
    """Build the mode-specific pinned system prompt (non-coding modes)."""
    normalized = normalize_mode(mode)
    names = tuple(str(name) for name in visible_tool_names)
    listed = ", ".join(names) if names else "none"
    if normalized == "coding":
        from delta_harness.cli import build_system_prompt

        return build_system_prompt(names, lane=lane)
    if normalized == "workflow":
        return (
            "You are DeltaHarness in workflow mode (headless deterministic "
            f"step runner, {lane} lane). "
            f"Use only the workflow tools ({listed}) and return strict JSON "
            "matching each step's output_schema. Zero-HITL execution requires "
            "the OS sandbox and network allowlist; never bypass them."
        )
    return (
        "You are DeltaHarness in multi-agent mode (orchestrator, "
        f"{lane} lane). "
        f"Use only the isolated multi-agent tools ({listed}). Delegate scoped "
        "work with spawn_subagent, coordinate through the blackboard, and "
        "keep final workspace merges policy-gated."
    )
