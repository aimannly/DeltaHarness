"""Symbol-targeted patching tool: ``patch_symbol`` (FR-07).

The model supplies replacement code (full symbol declaration or body-only
replacement) or a unified diff for one targeted symbol.  The tool validates
the resulting file syntax before writing, enforces the path guard and
write-back de-tokenization rules, and synchronises the File Ledger with
invalidated visibility.
"""

from __future__ import annotations

import difflib
import io
import os
import re
import sqlite3
import textwrap
import tokenize
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from delta_harness.compiler.vault import LocalTokenVault, WriteBackViolation
from delta_harness.ledger import file_ledger
from delta_harness.tools.ast_zoom import (
    Symbol,
    _strip_bom,
    detect_language,
    extract_symbols,
    find_symbols,
    validate_syntax,
)
from delta_harness.tools.base import (
    ConfirmFn,
    ToolConfirmationDenied,
    ToolDenied,
    ToolError,
)
from delta_harness.tools.files import (
    _check_read,
    _check_write,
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

__all__ = ["patch_symbol"]

_PY_DEF_NAME_RE = re.compile(
    r"^\s*(?:async\s+)?(?:def|class)\s+(?P<name>[A-Za-z_]\w*)"
)
_JS_HEADER_RE = re.compile(
    r"^\s*(?:export\s+(?:default\s+)?)?(?:declare\s+)?(?:async\s+)?"
    r"(?:abstract\s+)?(?:function\s*\*?\s+|class\s+|interface\s+|type\s+|enum\s+)"
    r"(?P<name>[A-Za-z_$][\w$]*)"
)
_JS_VAR_RE = re.compile(
    r"^\s*(?:export\s+)?(?:const|let|var)\s+(?P<name>[A-Za-z_$][\w$]*)"
    r"\s*(?::[^=]+)?="
)
_JS_METHOD_DECL_RE = re.compile(
    r"^\s*(?:(?:public|private|protected|static|async|readonly|override|get|set)\s+)*"
    r"(?P<name>[A-Za-z_$][\w$]*)\s*\([^)]*\)\s*(?::[^{;]+)?\{"
)
_HUNK_RE = re.compile(
    r"^@@\s+-(\d+)(?:,(\d+))?\s+\+(\d+)(?:,(\d+))?\s+@@"
)

_DIFF_SUMMARY_MAX_LINES = 24
_CONTROL_FLOW_KEYWORDS = {
    "python": frozenset({"return", "yield", "raise"}),
    "javascript": frozenset({"return", "yield", "throw"}),
}


def _python_code_names(text: str) -> set[str]:
    source = textwrap.dedent(text)
    try:
        return {
            token.string
            for token in tokenize.generate_tokens(io.StringIO(source).readline)
            if token.type == tokenize.NAME
        }
    except (IndentationError, SyntaxError, tokenize.TokenError):
        return set(re.findall(r"[A-Za-z_]\w*", source))


def _js_code_names(text: str) -> set[str]:
    from delta_harness.tools.ast_zoom import _mask_non_code

    masked, _ = _mask_non_code(text)
    return set(re.findall(r"[A-Za-z_$][\w$]*", masked))


def _check_body_only_flow_drop(
    symbol: Symbol,
    old_body: str,
    incoming_lines: list[str],
    language: str,
) -> None:
    keywords = _CONTROL_FLOW_KEYWORDS.get(
        language, _CONTROL_FLOW_KEYWORDS["javascript"]
    )
    if language == "python":
        old_names = _python_code_names(old_body)
        new_names = _python_code_names("\n".join(incoming_lines))
    else:
        old_names = _js_code_names(old_body)
        new_names = _js_code_names("\n".join(incoming_lines))
    dropped = sorted(old_names & keywords)
    if dropped and not (new_names & keywords):
        raise ToolError(
            f"body-only patch for {symbol.qualname} would drop existing "
            f"{', '.join(dropped)} statement(s); use a unified diff or "
            "provide the full declaration (header + body) instead",
            code="invalid_patch",
        )


def _diff_summary(before: str, after: str) -> list[str]:
    old_lines = before.splitlines()
    new_lines = after.splitlines()
    # Trim the unchanged prefix/suffix first: patch_symbol often runs on very
    # large files where only a small symbol region changed, and diffing the
    # whole file with difflib is unnecessarily expensive.
    prefix = 0
    limit = min(len(old_lines), len(new_lines))
    while prefix < limit and old_lines[prefix] == new_lines[prefix]:
        prefix += 1
    suffix = 0
    while (
        suffix < limit - prefix
        and old_lines[len(old_lines) - 1 - suffix]
        == new_lines[len(new_lines) - 1 - suffix]
    ):
        suffix += 1
    old_mid = old_lines[prefix : len(old_lines) - suffix if suffix else None]
    new_mid = new_lines[prefix : len(new_lines) - suffix if suffix else None]
    if not old_mid and not new_mid:
        return []
    # Keep diff work bounded even if the symbol replacement is enormous.
    if len(old_mid) + len(new_mid) > 2000:
        removed = [f"-{line}" for line in old_mid[:12]]
        added = [f"+{line}" for line in new_mid[:12]]
        return (removed + added + ["... diff truncated (large change)"])[
            :_DIFF_SUMMARY_MAX_LINES
        ]
    matcher = difflib.SequenceMatcher(
        None, old_mid, new_mid, autojunk=True
    )
    lines: list[str] = []
    truncated = False
    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag == "equal":
            continue
        for line in old_mid[i1:i2]:
            if len(lines) >= _DIFF_SUMMARY_MAX_LINES:
                truncated = True
                break
            lines.append(f"-{line}")
        if truncated:
            break
        for line in new_mid[j1:j2]:
            if len(lines) >= _DIFF_SUMMARY_MAX_LINES:
                truncated = True
                break
            lines.append(f"+{line}")
        if truncated:
            break
    if truncated:
        lines.append(
            f"... diff truncated after {_DIFF_SUMMARY_MAX_LINES} lines"
        )
    return lines


def _restore_or_error(
    vault: LocalTokenVault, text: str, target: Path
) -> str:
    try:
        return vault.restore_for_write(text, target)
    except WriteBackViolation as exc:
        raise ToolError(str(exc), code="write_back_violation") from exc


def _looks_like_unified_diff(text: str) -> bool:
    return any(_HUNK_RE.match(line) for line in text.splitlines())


def _parse_hunks(diff_text: str) -> list[dict[str, Any]]:
    lines = diff_text.splitlines()
    hunks: list[dict[str, Any]] = []
    index = 0
    while index < len(lines):
        match = _HUNK_RE.match(lines[index])
        if not match:
            index += 1
            continue
        old_start = int(match.group(1))
        old_count = int(match.group(2)) if match.group(2) is not None else 1
        new_start = int(match.group(3))
        new_count = int(match.group(4)) if match.group(4) is not None else 1
        old_lines: list[str] = []
        new_lines: list[str] = []
        index += 1
        while (
            index < len(lines)
            and (len(old_lines) < old_count or len(new_lines) < new_count)
        ):
            line = lines[index]
            if line.startswith("\\"):
                index += 1
                continue
            if line.startswith("+"):
                new_lines.append(line[1:])
            elif line.startswith("-"):
                old_lines.append(line[1:])
            elif line.startswith(" "):
                old_lines.append(line[1:])
                new_lines.append(line[1:])
            elif line == "":
                # Some diff producers drop the leading space on empty context.
                old_lines.append("")
                new_lines.append("")
            else:
                break
            index += 1
        hunks.append(
            {
                "old_start": old_start,
                "old_count": old_count,
                "new_start": new_start,
                "new_count": new_count,
                "old_lines": old_lines,
                "new_lines": new_lines,
            }
        )
    return hunks


def _try_apply_diff(
    base_text: str, diff_text: str, *, file_line_offset: int = 0
) -> str | None:
    """Apply unified diff hunks to *base_text* or return None if it fails."""
    hunks = _parse_hunks(diff_text)
    if not hunks:
        return None
    base_lines = base_text.splitlines()
    output: list[str] = []
    pos = 0
    for hunk in hunks:
        target_start = int(hunk["old_start"]) - 1 - int(file_line_offset)
        old_lines = hunk["old_lines"]
        new_lines = hunk["new_lines"]
        if target_start < pos or target_start < 0:
            return None
        if target_start + len(old_lines) > len(base_lines):
            return None
        if base_lines[target_start : target_start + len(old_lines)] != old_lines:
            return None
        output.extend(base_lines[pos:target_start])
        output.extend(new_lines)
        pos = target_start + len(old_lines)
    output.extend(base_lines[pos:])
    trailing = "\n" if base_text.endswith("\n") else ""
    return "\n".join(output) + trailing


def _dedent_lines(text: str) -> list[str]:
    expanded = text.replace("\r\n", "\n").replace("\r", "\n").expandtabs(4)
    dedented = textwrap.dedent(expanded)
    lines = dedented.split("\n")
    while lines and not lines[0].strip():
        lines.pop(0)
    while lines and not lines[-1].strip():
        lines.pop()
    return lines


def _indent_lines(lines: list[str], indent: str) -> list[str]:
    return [f"{indent}{line}" if line.strip() else "" for line in lines]


def _orig_indent(line: str) -> str:
    match = re.match(r"^[ \t]*", line)
    return match.group(0) if match else ""


def _select_symbol(
    symbols: list[Symbol], symbol_name: str
) -> Symbol:
    query = symbol_name.strip()
    if not query:
        raise ToolError("symbol_name must not be empty", code="invalid_arguments")
    normalized = query.replace("::", ".")
    if "#" in normalized:
        normalized = normalized.split("#", 1)[1]
    matches = find_symbols(symbols, normalized)
    if not matches:
        # Also try the original spelling (e.g. explicit qualname with ::).
        matches = find_symbols(symbols, query)
    if not matches:
        raise ToolError(f"symbol not found: {symbol_name!r}", code="symbol_not_found")
    exact = [item for item in matches if item.qualname == normalized]
    if len(exact) == 1:
        return exact[0]
    candidates = {item.qualname for item in matches}
    if len(candidates) > 1:
        raise ToolError(
            f"ambiguous symbol {symbol_name!r}; use a qualified name: "
            + ", ".join(sorted(candidates)),
            code="ambiguous_symbol",
        )
    return sorted(
        matches, key=lambda item: (item.qualname.count("."), item.start_line)
    )[0]


def _python_header_end(
    lines: list[str], def_idx: int, end_idx: int
) -> tuple[int, int]:
    """Return (line_index, colon_index) for a Python def/class header."""
    depth = 0
    quote: str | None = None
    escaped = False
    for line_idx in range(def_idx, end_idx):
        line = lines[line_idx]
        for col, ch in enumerate(line):
            if quote is not None:
                if escaped:
                    escaped = False
                elif ch == "\\":
                    escaped = True
                elif ch == quote:
                    quote = None
                continue
            if ch in ("'", '"'):
                quote = ch
                continue
            if ch == "#":
                break
            if ch in "([{":
                depth += 1
            elif ch in ")]}":
                depth = max(0, depth - 1)
            elif ch == ":" and depth == 0:
                return line_idx, col
    raise ToolError(
        "could not locate Python symbol header", code="invalid_arguments"
    )


def _python_incoming_is_full(
    incoming_lines: list[str], symbol: Symbol
) -> bool:
    """Return True only when the snippet is a declaration of *symbol* itself.

    A body-only snippet may legitimately define a nested helper or decorator;
    treating that as a full replacement would silently replace the outer
    symbol with its nested helper.
    """
    for raw in incoming_lines:
        stripped = raw.lstrip()
        if not stripped or stripped.startswith("#") or stripped.startswith("@"):
            continue
        match = _PY_DEF_NAME_RE.match(raw)
        return bool(match and match.group("name") == symbol.name)
    return False


def _build_python_replacement(
    lines: list[str],
    symbol: Symbol,
    incoming_lines: list[str],
) -> list[str]:
    start_idx = max(0, symbol.start_line - 1)
    end_idx = min(len(lines), symbol.end_line)
    def_idx = start_idx
    while def_idx < end_idx:
        stripped = lines[def_idx].lstrip()
        if re.match(r"^(?:async\s+def|def|class)\b", stripped):
            break
        def_idx += 1
    if def_idx >= end_idx:
        def_idx = start_idx
    decorators = lines[start_idx:def_idx]
    def_line = lines[def_idx] if def_idx < end_idx else ""
    orig_indent = _orig_indent(def_line)
    full = _python_incoming_is_full(incoming_lines, symbol)
    if full:
        block = incoming_lines
        first_line = incoming_lines[0].lstrip() if incoming_lines else ""
        if first_line.startswith("@") or not decorators:
            return _indent_lines(block, orig_indent)
        return decorators + _indent_lines(block, orig_indent)

    # Body-only replacement: preserve decorators and header, replace body.
    header_idx, colon_col = _python_header_end(lines, def_idx, end_idx)
    header_last = lines[header_idx]
    inline_body = header_last[colon_col + 1 :].strip()
    old_body_lines: list[str] = []
    inline_old = header_last[colon_col + 1 :]
    if inline_old.strip():
        old_body_lines.append(inline_old)
    old_body_lines.extend(lines[header_idx + 1 : end_idx])
    _check_body_only_flow_drop(
        symbol, "\n".join(old_body_lines), incoming_lines, "python"
    )
    header_lines = list(lines[def_idx : header_idx + 1])
    if inline_body:
        header_lines[-1] = header_last[: colon_col + 1]
    body_indent = orig_indent + "    "
    for body_idx in range(header_idx + 1, end_idx):
        candidate = lines[body_idx]
        if candidate.strip():
            body_indent = _orig_indent(candidate)
            break
    body = _indent_lines(incoming_lines, body_indent)
    return decorators + header_lines + body


def _build_js_replacement(
    original_segment: str,
    lines: list[str],
    symbol: Symbol,
    incoming_lines: list[str],
    newline: str,
) -> list[str]:
    start_idx = max(0, symbol.start_line - 1)
    end_idx = min(len(lines), symbol.end_line)
    original_line = lines[start_idx] if start_idx < len(lines) else ""
    orig_indent = _orig_indent(original_line)
    first_line = incoming_lines[0] if incoming_lines else ""
    joined_incoming = "\n".join(incoming_lines)
    header_match = _JS_HEADER_RE.match(first_line)
    method_match = _JS_METHOD_DECL_RE.match(first_line)
    var_match = _JS_VAR_RE.match(first_line)
    is_full_header = bool(
        header_match and header_match.group("name") == symbol.name
    )
    is_full_var = bool(
        var_match
        and var_match.group("name") == symbol.name
        and symbol.kind == "function"
        and ("=>" in joined_incoming or bool(re.search(r"\bfunction\b", joined_incoming)))
    )
    is_full_method = bool(
        method_match
        and symbol.kind == "method"
        and method_match.group("name") == symbol.name
    )
    full = is_full_header or is_full_var or is_full_method
    if full:
        return _indent_lines(incoming_lines, orig_indent)
    from delta_harness.tools.ast_zoom import (
        _find_matching_brace,
        _mask_non_code,
    )

    masked_segment, _ = _mask_non_code(original_segment)
    close_pos = masked_segment.rfind("}")
    open_pos: int | None = None
    search = 0
    while close_pos > 0:
        candidate = masked_segment.find("{", search, close_pos)
        if candidate < 0:
            break
        if _find_matching_brace(masked_segment, candidate) == close_pos:
            open_pos = candidate
            break
        search = candidate + 1
    if open_pos is None or close_pos <= open_pos:
        raise ToolError(
            "body-only patch requires a symbol with a braced body",
            code="invalid_arguments",
        )
    _check_body_only_flow_drop(
        symbol,
        original_segment[open_pos + 1 : close_pos],
        incoming_lines,
        "javascript",
    )
    body_indent = orig_indent + "    "
    for body_line in original_segment[open_pos + 1 : close_pos].splitlines():
        if body_line.strip():
            body_indent = _orig_indent(body_line)
            break
    body = newline.join(_indent_lines(incoming_lines, body_indent))
    patched = (
        original_segment[: open_pos + 1]
        + newline
        + body
        + newline
        + orig_indent
        + original_segment[close_pos:]
    )
    return patched.split(newline)


def patch_symbol(
    path: str | os.PathLike[str],
    symbol_name: str,
    new_code_or_diff: str,
    *,
    guard: PathGuard | None = None,
    vault: LocalTokenVault | None = None,
    config: Mapping[str, Any] | None = None,
    workspace: str | os.PathLike[str] | None = None,
    confirm_fn: ConfirmFn | None = None,
    conn: sqlite3.Connection | None = None,
    session_id: str = "session-1",
    epoch_number: int = 1,
    lane: str = "executor",
) -> str:
    """Replace one targeted symbol with validated code (or a unified diff)."""
    if not isinstance(symbol_name, str) or not symbol_name.strip():
        raise ToolError("symbol_name must not be empty", code="invalid_arguments")
    if not isinstance(new_code_or_diff, str) or not new_code_or_diff.strip():
        raise ToolError(
            "new_code_or_diff must not be empty", code="invalid_arguments"
        )
    cfg = _load_cfg(config)
    guard = _guard_or_default(guard, workspace, cfg)
    vault = _vault_or_default(vault)
    target = _resolve(path, workspace)
    summary = f"patch symbol {symbol_name.strip()}"
    confirmed = _check_write(
        target, guard, summary=summary, confirm_fn=confirm_fn
    )
    _check_read(
        target,
        guard,
        summary=f"read {path}",
        confirm_fn=confirm_fn,
        confirmed=confirmed,
    )
    try:
        with open_verified(
            target, "r", guard=guard, operation="read", confirmed=confirmed
        ) as handle:
            raw_original = handle.read()
    except PathDenied as exc:
        raise ToolDenied(str(exc), code="path_denied") from exc
    except UnicodeDecodeError as exc:
        raise ToolError(
            f"cannot decode {target} as UTF-8: {exc}", code="read_error"
        ) from exc
    except OSError as exc:
        raise ToolError(f"cannot read {target}: {exc}", code="read_error") from exc

    has_bom = raw_original.startswith("\ufeff")
    original = _strip_bom(raw_original)
    scrubbed_input_text = vault.scrub(new_code_or_diff).text
    restored_input = _restore_or_error(vault, scrubbed_input_text, target)
    language = detect_language(target)
    if language in {"javascript", "typescript"}:
        original_error = validate_syntax(original, target)
        if original_error is not None:
            raise ToolError(
                f"cannot patch invalid source: {original_error}",
                code="syntax_error",
            )
    try:
        symbols = extract_symbols(original, target)
    except SyntaxError as exc:
        raise ToolError(
            f"cannot parse source to locate symbol: {exc}",
            code="syntax_error",
        ) from exc
    symbol = _select_symbol(symbols, symbol_name)

    newline = "\r\n" if "\r\n" in original else "\n"
    had_trailing_newline = original.endswith(("\n", "\r"))
    lines = original.splitlines()
    start_idx = max(0, symbol.start_line - 1)
    end_idx = min(len(lines), symbol.end_line)
    original_segment = newline.join(lines[start_idx:end_idx])

    updated: str | None = None
    if _looks_like_unified_diff(restored_input):
        # First try applying hunk coordinates relative to the symbol segment
        # (both relative-to-segment and original-file line numbers), then try
        # the whole file.
        candidates = [
            _try_apply_diff(original_segment, restored_input),
            _try_apply_diff(
                original_segment, restored_input, file_line_offset=start_idx
            ),
        ]
        applied_syntax_error: str | None = None
        for patched_segment in candidates:
            if patched_segment is None:
                continue
            replacement_lines = patched_segment.splitlines()
            new_lines = list(lines)
            new_lines[start_idx:end_idx] = replacement_lines
            candidate = newline.join(new_lines) + (
                newline if had_trailing_newline else ""
            )
            candidate_error = validate_syntax(candidate, target)
            if candidate_error is None:
                updated = candidate
                break
            applied_syntax_error = candidate_error
        if updated is None:
            whole = _try_apply_diff(original, restored_input)
            if whole is not None:
                whole_error = validate_syntax(whole, target)
                if whole_error is None:
                    updated = whole
                else:
                    applied_syntax_error = whole_error
        if updated is None:
            if applied_syntax_error is not None:
                raise ToolError(
                    f"syntax error after patch: {applied_syntax_error}",
                    code="syntax_error",
                )
            raise ToolError(
                "unified diff could not be applied cleanly to the target symbol",
                code="invalid_patch",
            )
    else:
        incoming_lines = _dedent_lines(restored_input)
        if not incoming_lines:
            raise ToolError(
                "new_code_or_diff contains no code", code="invalid_arguments"
            )
        if language == "python":
            replacement_lines = _build_python_replacement(
                lines, symbol, incoming_lines
            )
        else:
            replacement_lines = _build_js_replacement(
                original_segment,
                lines,
                symbol,
                incoming_lines,
                newline,
            )
        new_lines = list(lines)
        new_lines[start_idx:end_idx] = replacement_lines
        updated = newline.join(new_lines) + (
            newline if had_trailing_newline else ""
        )

    syntax_error = validate_syntax(updated, target)
    if syntax_error is not None:
        raise ToolError(
            f"syntax error after patch: {syntax_error}",
            code="syntax_error",
        )
    written = ("\ufeff" if has_bom else "") + updated
    try:
        with open_verified(
            target, "w", guard=guard, operation="write", confirmed=confirmed
        ) as handle:
            handle.write(written)
    except PathDenied as exc:
        raise ToolDenied(str(exc), code="path_denied") from exc
    except PathConfirmationRequired as exc:
        raise ToolConfirmationDenied(str(exc)) from exc
    except OSError as exc:
        raise ToolError(f"cannot write {target}: {exc}", code="write_error") from exc

    if conn is not None:
        # The model only supplied the symbol replacement, not the full file:
        # advance the snapshot hash while invalidating visible line ranges.
        file_ledger.sync_after_write(
            conn,
            session_id,
            target,
            vault.scrub(written, origin_path=target),
            file_ledger.hash_text(written),
            lane=lane,
            epoch_number=epoch_number,
            zoom_level="L2",
            in_active_context=False,
            vault=vault,
        )
    summary_lines = [f"patched {path}::{symbol.qualname}"]
    summary_lines.extend(_diff_summary(original, updated))
    return vault.scrub(
        "\n".join(summary_lines), origin_path=target
    ).text
