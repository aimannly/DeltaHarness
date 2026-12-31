"""AST Zoom Lens tool: ``read_zoom`` L0-L3 (FR-07).

The tool reads a source file through :class:`PathGuard`, renders the requested
zoom level locally (Python ``ast``, lightweight JS/TS scanner, or regex
fallback), scrubs secrets through :class:`LocalTokenVault`, and records the
full scrubbed snapshot in the File Ledger.  L0/L1 map views never mark raw
body lines as visible, while L2 records exactly the targeted symbol range.
"""

from __future__ import annotations

import os
import sqlite3
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from delta_harness.compiler.vault import LocalTokenVault
from delta_harness.ledger import file_ledger
from delta_harness.tools import receipts
from delta_harness.tools.ast_zoom import (
    SymbolNotFound,
    _strip_bom,
    extract_symbols,
    find_symbols,
    normalize_level,
    zoom_source,
)
from delta_harness.tools.base import (
    ConfirmFn,
    ToolConfirmationDenied,
    ToolDenied,
    ToolError,
    ephemeral_ledger,
    tool_limits,
)
from delta_harness.tools.files import (
    _check_read,
    _guard_or_default,
    _load_cfg,
    _resolve,
    _vault_or_default,
)
from delta_harness.tools.path_guard import (
    PathConfirmationRequired,
    PathDenied,
    PathGuard,
    open_verified,
)

__all__ = ["read_zoom", "zoom_source"]


def _display_path(
    target: Path,
    raw_path: str | os.PathLike[str],
    workspace: str | os.PathLike[str] | None,
) -> str:
    """Return a workspace-relative POSIX label for zoom output headers.

    Keeping the label relative avoids leaking absolute host paths into the
    model context (and prevents high-entropy temp paths from being mistaken
    for base64 secrets by the Local Token Vault).
    """
    base = Path(workspace) if workspace is not None else Path.cwd()
    try:
        return target.resolve().relative_to(base.resolve()).as_posix()
    except (OSError, ValueError):
        return Path(raw_path).as_posix()


def _symbol_range(
    source: str, target: Path, symbol: str | None
) -> list[tuple[int, int]] | None:
    if not symbol:
        return None
    queries = [
        part.strip()
        for part in symbol.replace("\n", ",").split(",")
        if part.strip()
    ]
    if not queries:
        return None
    try:
        symbols = extract_symbols(source, target)
    except SyntaxError:
        return None
    ranges: list[tuple[int, int]] = []
    for query in queries:
        matches = find_symbols(symbols, query)
        if not matches:
            return None
        matches = sorted(
            matches, key=lambda item: (item.qualname.count("."), item.start_line)
        )
        chosen = matches[0]
        ranges.append((chosen.start_line, chosen.end_line))
    if not ranges:
        return None
    return ranges


def read_zoom(
    path: str | os.PathLike[str],
    level: str | int = "L0",
    symbol: str | None = None,
    *,
    symbol_name: str | None = None,
    guard: PathGuard | None = None,
    vault: LocalTokenVault | None = None,
    conn: sqlite3.Connection | None = None,
    session_id: str = "session-1",
    config: Mapping[str, Any] | None = None,
    workspace: str | os.PathLike[str] | None = None,
    confirm_fn: ConfirmFn | None = None,
    epoch_number: int = 1,
    lane: str = "executor",
    turn_id: int | None = None,
) -> str:
    """Read a source file at zoom level L0/L1/L2/L3.

    * L0: exported symbols, classes and function signatures with line ranges.
    * L1: imports, signatures, parameter types and short docstrings.
    * L2: full body of one or more targeted symbols (``symbol`` required).
    * L3: raw file content, subject to tool output limits and the File Ledger.

    Malformed Python/JS/TS source at L0-L2 degrades gracefully to a bounded
    line-numbered slice highlighting the parser error location.
    """
    if symbol is None and symbol_name is not None:
        symbol = symbol_name
    try:
        normalized = normalize_level(level)
    except ValueError as exc:
        raise ToolError(str(exc), code="invalid_arguments") from exc
    if normalized == "L2" and not (symbol and symbol.strip()):
        raise ToolError(
            "L2 zoom requires a symbol name", code="invalid_arguments"
        )

    cfg = _load_cfg(config)
    guard = _guard_or_default(guard, workspace, cfg)
    vault = _vault_or_default(vault)
    target = _resolve(path, workspace)
    confirmed = _check_read(
        target,
        guard,
        summary=f"read_zoom {path}",
        confirm_fn=confirm_fn,
    )
    try:
        with open_verified(
            target, "r", guard=guard, operation="read", confirmed=confirmed
        ) as handle:
            raw_content = handle.read()
    except PathDenied as exc:
        raise ToolDenied(str(exc), code="path_denied") from exc
    except PathConfirmationRequired as exc:
        raise ToolConfirmationDenied(str(exc)) from exc
    except UnicodeDecodeError as exc:
        raise ToolError(
            f"cannot decode {target} as UTF-8: {exc}", code="read_error"
        ) from exc
    except OSError as exc:
        raise ToolError(f"cannot read {target}: {exc}", code="read_error") from exc

    has_bom = raw_content.startswith("\ufeff")
    content = _strip_bom(raw_content)
    try:
        display_path = _display_path(target, path, workspace)
        rendered_raw = zoom_source(content, display_path, normalized, symbol)
    except SymbolNotFound as exc:
        raise ToolError(str(exc), code="symbol_not_found") from exc
    except ValueError as exc:
        raise ToolError(str(exc), code="invalid_arguments") from exc
    except SyntaxError as exc:  # pragma: no cover - zoom_source catches it
        from delta_harness.tools.ast_zoom import syntax_error_fallback

        rendered_raw = syntax_error_fallback(display_path, content, exc)

    origin = str(target)
    max_lines, max_bytes = tool_limits(cfg)
    line_count = len(rendered_raw.splitlines())
    byte_count = len(rendered_raw.encode("utf-8"))
    if line_count > max_lines or byte_count > max_bytes:
        owned = False
        receipt_conn = conn
        if receipt_conn is None:
            receipt_conn = ephemeral_ledger(session_id)
            owned = True
        try:
            receipt = receipts.create_receipt(
                receipt_conn,
                vault,
                session_id=session_id,
                tool_name="read_zoom",
                command_or_target=f"{path} ({normalized})",
                raw_output=rendered_raw,
                exit_code=0,
                epoch_number=epoch_number,
                lane=lane,
                turn_id=turn_id,
                origin_path=origin,
            )
        finally:
            if owned:
                receipt_conn.close()
        return receipt.pointer

    rendered_scrubbed = vault.scrub(rendered_raw, origin_path=origin)
    if conn is None:
        return rendered_scrubbed.text

    # Keep the ledger snapshot/hash consistent with the raw bytes on disk
    # (including an optional UTF-8 BOM), while parsing/rendering used the BOM-
    # stripped text above.
    full_scrubbed = vault.scrub(raw_content, origin_path=origin)
    digest = file_ledger.hash_text(raw_content)
    if normalized == "L3":
        line_count = len(raw_content.splitlines())
        result = file_ledger.register_or_check(
            conn,
            session_id,
            target,
            1,
            line_count,
            full_scrubbed,
            digest,
            lane=lane,
            epoch_number=epoch_number,
            zoom_level="L3",
            vault=vault,
            config=cfg,
        )
        if not raw_content:
            return rendered_scrubbed.text
        if has_bom and result.decision == "full":
            return rendered_scrubbed.text
        return result.output.text

    visible_ranges: list[tuple[int, int]] | None = None
    if normalized == "L2" and not rendered_raw.startswith("# L3 fallback"):
        visible_ranges = _symbol_range(content, target, symbol)
    result = file_ledger.register_zoom_or_check(
        conn,
        session_id,
        target,
        full_scrubbed,
        digest,
        zoom_level=normalized,
        visible_ranges=visible_ranges,
        rendered_output=rendered_scrubbed,
        lane=lane,
        epoch_number=epoch_number,
        vault=vault,
        config=cfg,
    )
    return result.output.text
