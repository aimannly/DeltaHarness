"""OpenAI-compatible JSON schemas for the locked toolset."""

from __future__ import annotations

from typing import Any

LOCKED_TOOL_NAMES: tuple[str, ...] = (
    "read_file",
    "write_file",
    "replace_text",
    "shell",
    "inspect_receipt",
    "rehydrate_ref",
    "read_zoom",
    "patch_symbol",
    "ripgrep",
)

# Strictly read-only exploration toolset exposed to the Planner lane.  The
# locked order from ``LOCKED_TOOL_NAMES`` is preserved.
PLANNER_TOOL_NAMES: tuple[str, ...] = (
    "inspect_receipt",
    "rehydrate_ref",
    "read_zoom",
    "ripgrep",
)

PLANNER_ALLOWED_LEVELS: tuple[str, ...] = ("L0", "L1", "L2")


def planner_tool_schemas() -> list[dict[str, Any]]:
    """Return the filtered read-only tool schemas sent to the Planner model."""
    schemas: list[dict[str, Any]] = []
    for schema in tool_schemas():
        function = schema.get("function", {})
        name = str(function.get("name") or "")
        if name not in PLANNER_TOOL_NAMES:
            continue
        if name == "read_zoom":
            parameters = function.setdefault("parameters", {})
            properties = parameters.setdefault("properties", {})
            level = properties.get("level")
            if isinstance(level, dict):
                level["enum"] = list(PLANNER_ALLOWED_LEVELS)
                level["description"] = (
                    "Planner zoom depth: L0 map, L1 interface, or L2 targeted "
                    "symbol body (L3 raw content is not available to Planner)."
                )
            function["description"] = (
                "Read-only AST Zoom Lens for planning: L0 map of exports and "
                "signatures, L1 interface with docstrings, or L2 targeted "
                "symbol body. L3 raw full-file reads are disabled for Planner."
            )
        schemas.append(schema)
    return schemas


def inspect_receipt_schema() -> dict[str, Any]:
    """Compact schema for inspect_receipt (one required argument)."""
    return {
        "name": "inspect_receipt",
        "description": (
            "Inspect a bounded, re-scrubbed slice of a stored RCPT-XX artifact."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "receipt_id": {"type": "string", "description": "e.g. RCPT-01"},
                "grep": {"type": "string", "description": "optional substring filter"},
                "lines": {"type": "integer", "minimum": 1, "maximum": 200},
            },
            "required": ["receipt_id"],
            "additionalProperties": False,
        },
    }


def rehydrate_ref_schema() -> dict[str, Any]:
    """Schema for rehydrate_ref (two required arguments: file_id, line_range).

    Session and lane scoping is supplied by the harness; the model cannot
    choose another session.
    """
    return {
        "name": "rehydrate_ref",
        "description": (
            "Rehydrate a bounded slice of a stored file reference for the "
            "current session/lane with strict range validation."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "file_id": {"type": "string", "description": "e.g. f01"},
                "line_range": {"type": "string", "description": "e.g. L40-95 or L12"},
            },
            "required": ["file_id", "line_range"],
            "additionalProperties": False,
        },
    }


def read_zoom_schema() -> dict[str, Any]:
    """Schema for read_zoom (L0-L3 AST/regex zoomed reads)."""
    return {
        "name": "read_zoom",
        "description": (
            "Read a source file through the AST Zoom Lens: L0 map of "
            "exports/signatures, L1 interface with docstrings, L2 full body "
            "of targeted symbol(s), or L3 raw content. Malformed source "
            "degrades to a bounded L3 error slice."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "path": {"type": "string"},
                "level": {
                    "type": "string",
                    "enum": ["L0", "L1", "L2", "L3"],
                    "description": "Zoom depth; defaults to L0.",
                },
                "symbol": {
                    "type": "string",
                    "description": (
                        "Symbol name (optionally qualified, comma-separated) "
                        "required for L2."
                    ),
                },
            },
            "required": ["path"],
            "additionalProperties": False,
        },
    }


def ripgrep_schema() -> dict[str, Any]:
    """Schema for the read-only ripgrep search tool."""
    return {
        "name": "ripgrep",
        "description": (
            "Read-only regex search across workspace files. Respects "
            "deny_paths and watcher_ignore, scrubs secrets and returns an "
            "RCPT-XX pointer for large output."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "pattern": {
                    "type": "string",
                    "description": "Regular expression to search for.",
                },
                "path": {
                    "type": "string",
                    "description": "File or directory relative to workspace (default .).",
                },
                "glob": {
                    "type": "string",
                    "description": "Optional file glob filter, e.g. *.py.",
                },
                "case_sensitive": {
                    "type": "boolean",
                    "description": "Case-sensitive search (default true).",
                },
                "max_results": {
                    "type": "integer",
                    "minimum": 1,
                    "maximum": 5000,
                    "description": "Maximum match lines to return.",
                },
            },
            "required": ["pattern"],
            "additionalProperties": False,
        },
    }


def patch_symbol_schema() -> dict[str, Any]:
    """Schema for patch_symbol (validated symbol-scoped edits)."""
    return {
        "name": "patch_symbol",
        "description": (
            "Replace one targeted symbol using full declaration code, a "
            "body-only snippet, or a unified diff. A snippet without a "
            "matching def/class/function header REPLACES the ENTIRE body of "
            "the symbol; to change only part of a symbol, use a unified "
            "diff or replace_text instead. The resulting file is "
            "syntax-validated before it is written."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "path": {"type": "string"},
                "symbol_name": {
                    "type": "string",
                    "description": "Qualified symbol name, e.g. Class.method.",
                },
                "new_code_or_diff": {
                    "type": "string",
                    "description": (
                        "Full replacement declaration, body-only snippet, or "
                        "unified diff for the targeted symbol. A snippet "
                        "without a matching def/class/function header "
                        "REPLACES the ENTIRE body of the symbol (it is not a "
                        "partial or line-level edit); to change only part of "
                        "the symbol, use a unified diff or replace_text."
                    ),
                },
            },
            "required": ["path", "symbol_name", "new_code_or_diff"],
            "additionalProperties": False,
        },
    }


def tool_schemas() -> list[dict[str, Any]]:
    """Return the locked toolset in OpenAI function-calling format."""
    tools: list[dict[str, Any]] = [
        {
            "type": "function",
            "function": {
                "name": "read_file",
                "description": "Read a UTF-8 text file (optionally a 1-based line range).",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "path": {"type": "string"},
                        "start_line": {"type": "integer", "minimum": 1},
                        "end_line": {"type": "integer", "minimum": 1},
                    },
                    "required": ["path"],
                    "additionalProperties": False,
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "write_file",
                "description": "Create or overwrite a text file.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "path": {"type": "string"},
                        "content": {"type": "string"},
                    },
                    "required": ["path", "content"],
                    "additionalProperties": False,
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "replace_text",
                "description": "Replace exact text in an existing file.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "path": {"type": "string"},
                        "old_text": {"type": "string"},
                        "new_text": {"type": "string"},
                    },
                    "required": ["path", "old_text", "new_text"],
                    "additionalProperties": False,
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "shell",
                "description": (
                    "Run a shell command after mandatory manual confirmation "
                    "(PowerShell on Windows). Returns an RCPT-XX pointer."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "command": {"type": "string"},
                        "timeout_sec": {"type": "integer", "minimum": 1, "maximum": 600},
                    },
                    "required": ["command"],
                    "additionalProperties": False,
                },
            },
        },
        {
            "type": "function",
            "function": inspect_receipt_schema(),
        },
        {
            "type": "function",
            "function": rehydrate_ref_schema(),
        },
        {
            "type": "function",
            "function": read_zoom_schema(),
        },
        {
            "type": "function",
            "function": patch_symbol_schema(),
        },
        {
            "type": "function",
            "function": ripgrep_schema(),
        },
    ]
    return tools
