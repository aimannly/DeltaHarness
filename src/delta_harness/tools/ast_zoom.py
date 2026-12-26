"""Local AST/regex Zoom Lens core for Python, JS and TS files (FR-07).

This module is deliberately dependency-free: Python uses the standard ``ast``
module, while JavaScript/TypeScript use a small brace-aware scanner and regular
expressions.  Unknown formats fall back to a conservative regex outline.
"""

from __future__ import annotations

import ast
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

__all__ = [
    "Symbol",
    "SymbolNotFound",
    "detect_language",
    "extract_symbols",
    "find_symbol",
    "find_symbols",
    "normalize_level",
    "render_l0",
    "render_l1",
    "render_l2",
    "syntax_error_fallback",
    "validate_syntax",
    "zoom_source",
]

_VALID_LEVELS = {"L0", "L1", "L2", "L3"}


class SymbolNotFound(LookupError):
    """Raised when a requested symbol cannot be found in a source file."""


@dataclass(frozen=True)
class Symbol:
    name: str
    qualname: str
    kind: str  # function | method | class | interface | type | variable
    start_line: int
    end_line: int
    signature: str
    docstring: str = ""
    language: str = "text"
    exported: bool = True

    @property
    def line_range(self) -> tuple[int, int]:
        return self.start_line, self.end_line


def normalize_level(level: str | int | None) -> str:
    """Return ``L0``..``L3`` or raise ``ValueError``."""
    if level is None:
        return "L0"
    if isinstance(level, bool):
        raise ValueError("invalid zoom level: True")
    if isinstance(level, int):
        candidate = f"L{level}"
    else:
        text = str(level).strip().upper()
        if text.isdigit():
            candidate = f"L{text}"
        elif text.startswith("L"):
            candidate = text
        else:
            candidate = text
    if candidate not in _VALID_LEVELS:
        raise ValueError(f"invalid zoom level: {level!r} (expected L0, L1, L2 or L3)")
    return candidate


def detect_language(path: str | Path | None) -> str:
    suffix = Path(path).suffix.lower() if path is not None else ""
    if suffix in {".py", ".pyi", ".pyw"}:
        return "python"
    if suffix in {".js", ".jsx", ".mjs", ".cjs"}:
        return "javascript"
    if suffix in {".ts", ".tsx", ".mts", ".cts"}:
        return "typescript"
    if suffix == ".json":
        return "json"
    if suffix in {".md", ".markdown", ".rst"}:
        return "markdown"
    return "text"


# --- Shared helpers ---------------------------------------------------------


def _single_line(text: str, *, limit: int = 180) -> str:
    collapsed = re.sub(r"\s+", " ", text).strip()
    if len(collapsed) > limit:
        collapsed = collapsed[: limit - 3].rstrip() + "..."
    return collapsed


def _doc_first_line(doc: str | None) -> str:
    if not doc:
        return ""
    for line in str(doc).strip().splitlines():
        stripped = line.strip()
        if stripped:
            return _single_line(stripped, limit=140)
    return ""


def _strip_bom(source: str) -> str:
    """Remove a leading UTF-8 BOM character before parsing/rendering."""
    return source[1:] if source.startswith("\ufeff") else source


def _line_count(source: str) -> int:
    return len(source.splitlines())


def _leading_indent(line: str) -> int:
    return len(line) - len(line.lstrip(" \t"))


# --- Python extraction ------------------------------------------------------


def _python_arg_parts(args: ast.arguments) -> list[str]:
    def fmt(arg: ast.arg, default: ast.expr | None = None) -> str:
        value = arg.arg
        if arg.annotation is not None:
            try:
                value += f": {ast.unparse(arg.annotation)}"
            except Exception:
                pass
        if default is not None:
            try:
                value += f"={ast.unparse(default)}"
            except Exception:
                value += "=..."
        return value

    positional = list(getattr(args, "posonlyargs", []) or []) + list(args.args)
    defaults: list[ast.expr | None] = [None] * (len(positional) - len(args.defaults))
    defaults.extend(list(args.defaults))
    parts: list[str] = []
    for index, arg in enumerate(positional):
        part = fmt(arg, defaults[index])
        parts.append(part)
        if getattr(args, "posonlyargs", None) and index == len(args.posonlyargs) - 1:
            parts.append("/")
    if args.vararg is not None:
        parts.append("*" + fmt(args.vararg))
    elif args.kwonlyargs:
        parts.append("*")
    for arg, default in zip(args.kwonlyargs, args.kw_defaults):
        parts.append(fmt(arg, default))
    if args.kwarg is not None:
        parts.append("**" + fmt(args.kwarg))
    return parts


def _python_signature(node: ast.AST) -> str:
    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
        prefix = "async def" if isinstance(node, ast.AsyncFunctionDef) else "def"
        args = ", ".join(_python_arg_parts(node.args))
        returns = ""
        if node.returns is not None:
            try:
                returns = f" -> {ast.unparse(node.returns)}"
            except Exception:
                returns = " -> ..."
        return f"{prefix} {node.name}({args}){returns}"
    if isinstance(node, ast.ClassDef):
        bases = []
        for base in node.bases:
            try:
                bases.append(ast.unparse(base))
            except Exception:
                pass
        for keyword in node.keywords:
            try:
                rendered = ast.unparse(keyword.value)
                bases.append(
                    f"{keyword.arg}={rendered}" if keyword.arg else f"**{rendered}"
                )
            except Exception:
                pass
        return f"class {node.name}({', '.join(bases)})" if bases else f"class {node.name}"
    return getattr(node, "name", "symbol")


def _python_start_line(node: ast.AST) -> int:
    starts = [getattr(node, "lineno", 1)]
    for decorator in getattr(node, "decorator_list", []) or []:
        starts.append(getattr(decorator, "lineno", starts[0]))
    return min(starts)


def _python_symbols(source: str, path: str | Path | None = None) -> list[Symbol]:
    source = _strip_bom(source)
    tree = ast.parse(source, filename=str(path or "<memory>"))
    exported_names: set[str] | None = None
    for stmt in tree.body:
        if isinstance(stmt, ast.Assign):
            for target in stmt.targets:
                if isinstance(target, ast.Name) and target.id == "__all__":
                    try:
                        value = ast.literal_eval(stmt.value)
                        if isinstance(value, (list, tuple, set)):
                            exported_names = {str(item) for item in value}
                    except Exception:
                        pass
    symbols: list[Symbol] = []

    def visit(
        body: Sequence[ast.stmt],
        prefix: str = "",
        depth: int = 0,
    ) -> None:
        for stmt in body:
            if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
                qualname = f"{prefix}.{stmt.name}" if prefix else stmt.name
                kind = "method" if prefix else "function"
                end_line = int(getattr(stmt, "end_lineno", stmt.lineno) or stmt.lineno)
                exported = (
                    stmt.name in exported_names
                    if exported_names is not None and not prefix
                    else not stmt.name.startswith("_")
                )
                symbols.append(
                    Symbol(
                        name=stmt.name,
                        qualname=qualname,
                        kind=kind,
                        start_line=_python_start_line(stmt),
                        end_line=end_line,
                        signature=_single_line(_python_signature(stmt)),
                        docstring=_doc_first_line(ast.get_docstring(stmt)),
                        language="python",
                        exported=exported,
                    )
                )
                if depth < 2:
                    visit(stmt.body, qualname, depth + 1)
            elif isinstance(stmt, ast.ClassDef):
                qualname = f"{prefix}.{stmt.name}" if prefix else stmt.name
                end_line = int(getattr(stmt, "end_lineno", stmt.lineno) or stmt.lineno)
                symbols.append(
                    Symbol(
                        name=stmt.name,
                        qualname=qualname,
                        kind="class",
                        start_line=_python_start_line(stmt),
                        end_line=end_line,
                        signature=_single_line(_python_signature(stmt)),
                        docstring=_doc_first_line(ast.get_docstring(stmt)),
                        language="python",
                        exported=(
                            stmt.name in exported_names
                            if exported_names is not None and not prefix
                            else not stmt.name.startswith("_")
                        ),
                    )
                )
                visit(stmt.body, qualname, depth + 1)
            elif depth == 0 and isinstance(stmt, (ast.Assign, ast.AnnAssign)):
                targets: list[ast.expr]
                if isinstance(stmt, ast.Assign):
                    targets = list(stmt.targets)
                else:
                    targets = [stmt.target]
                for target in targets:
                    if isinstance(target, ast.Name):
                        name = target.id
                        if name.startswith("__") and name not in {"__all__"}:
                            continue
                        # Only keep public-looking constants/variables to keep L0 compact.
                        if not (name.isupper() or (exported_names and name in exported_names)):
                            continue
                        line = _python_start_line(stmt)
                        end_line = int(getattr(stmt, "end_lineno", line) or line)
                        symbols.append(
                            Symbol(
                                name=name,
                                qualname=name,
                                kind="variable",
                                start_line=line,
                                end_line=end_line,
                                signature=f"{name} = ...",
                                language="python",
                                exported=bool(exported_names and name in exported_names)
                                or not name.startswith("_"),
                            )
                        )

    visit(tree.body)
    symbols.sort(key=lambda s: (s.start_line, -s.end_line, s.qualname))
    return symbols


def _python_imports(source: str) -> list[tuple[int, str]]:
    source = _strip_bom(source)
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return [
            (index, line.strip())
            for index, line in enumerate(source.splitlines(), start=1)
            if re.match(r"^\s*(?:import|from)\s+", line)
        ]
    imports: list[tuple[int, str]] = []
    for stmt in tree.body:
        if isinstance(stmt, (ast.Import, ast.ImportFrom)):
            line = int(getattr(stmt, "lineno", 1))
            try:
                rendered = ast.unparse(stmt)
            except Exception:
                rendered = source.splitlines()[line - 1].strip()
            imports.append((line, _single_line(rendered, limit=160)))
    return imports


# --- JavaScript / TypeScript extraction ------------------------------------


_REGEX_PRECEDERS = set("([{=,:;!&|?+-*%^~<>")
_REGEX_PRECEDING_WORDS = frozenset(
    {
        "return",
        "case",
        "throw",
        "in",
        "of",
        "typeof",
        "void",
        "delete",
        "new",
        "else",
        "do",
        "yield",
        "await",
        "instanceof",
    }
)


def _looks_like_regex_start(source: str, slash_index: int) -> bool:
    """Best-effort heuristic: is ``/`` at *slash_index* a regex literal?"""
    index = slash_index - 1
    while index >= 0 and source[index] in " \t\r\n":
        index -= 1
    if index < 0:
        return True
    previous = source[index]
    if previous in _REGEX_PRECEDERS:
        return True
    word_end = index
    while index >= 0 and (source[index].isalnum() or source[index] in "_$"):
        index -= 1
    word = source[index + 1 : word_end + 1]
    return word in _REGEX_PRECEDING_WORDS


def _mask_non_code(source: str) -> tuple[str, str | None]:
    """Replace comments/strings/regexes with spaces, preserving offsets/newlines.

    Returns ``(masked, error)`` where *error* describes an unterminated string,
    regex or block comment (used by the lightweight JS/TS syntax validator).
    """
    out = list(source)
    i = 0
    n = len(source)
    line = 1

    def blank(start: int, end: int) -> None:
        for idx in range(start, end):
            if out[idx] not in "\r\n":
                out[idx] = " "

    while i < n:
        ch = source[i]
        if ch == "\n":
            line += 1
            i += 1
            continue
        if ch == "/" and i + 1 < n and source[i + 1] == "/":
            start = i
            while i < n and source[i] not in "\r\n":
                i += 1
            blank(start, i)
            continue
        if ch == "/" and i + 1 < n and source[i + 1] == "*":
            start = i
            start_line = line
            i += 2
            while i + 1 < n and not (source[i] == "*" and source[i + 1] == "/"):
                if source[i] == "\n":
                    line += 1
                i += 1
            if i + 1 >= n:
                return "".join(out), f"unterminated block comment at line {start_line}"
            i += 2
            blank(start, i)
            continue
        if ch == "/" and _looks_like_regex_start(source, i):
            start = i
            start_line = line
            i += 1
            in_class = False
            escaped = False
            closed = False
            while i < n:
                current = source[i]
                if current == "\n":
                    break
                if escaped:
                    escaped = False
                    i += 1
                    continue
                if current == "\\":
                    escaped = True
                    i += 1
                    continue
                if current == "[":
                    in_class = True
                    i += 1
                    continue
                if current == "]":
                    in_class = False
                    i += 1
                    continue
                if current == "/" and not in_class:
                    i += 1
                    while i < n and source[i].isalpha():
                        i += 1
                    closed = True
                    break
                i += 1
            if not closed:
                return "".join(out), f"unterminated regex at line {start_line}"
            blank(start, i)
            continue
        if ch in ("'", '"', "`"):
            quote = ch
            start = i
            start_line = line
            i += 1
            escaped = False
            while i < n:
                current = source[i]
                if current == "\n" and quote != "`" and not escaped:
                    return (
                        "".join(out),
                        f"unterminated string at line {start_line}",
                    )
                if escaped:
                    escaped = False
                    i += 1
                    continue
                if current == "\\":
                    escaped = True
                    i += 1
                    continue
                if current == quote:
                    i += 1
                    break
                if current == "\n":
                    line += 1
                i += 1
            else:
                return (
                    "".join(out),
                    f"unterminated string at line {start_line}",
                )
            blank(start, i)
            continue
        i += 1
    return "".join(out), None


def _line_of_offset(source: str, offset: int) -> int:
    return source.count("\n", 0, max(0, offset)) + 1


def _find_matching_brace(masked: str, open_index: int) -> int | None:
    if open_index < 0 or open_index >= len(masked) or masked[open_index] != "{":
        return None
    depth = 0
    pairs = {"{": "}", "(": ")", "[": "]"}
    closers = set(pairs.values())
    stack: list[str] = []
    for index in range(open_index, len(masked)):
        ch = masked[index]
        if ch in pairs:
            stack.append(pairs[ch])
        elif ch in closers:
            if not stack or stack[-1] != ch:
                return None
            stack.pop()
            if not stack:
                return index
    return None


def _find_next_body_brace(masked: str, start: int, limit: int) -> int | None:
    paren = 0
    bracket = 0
    angle = 0
    for index in range(start, min(limit, len(masked))):
        ch = masked[index]
        if ch == "(":
            paren += 1
        elif ch == ")":
            paren = max(0, paren - 1)
        elif ch == "[":
            bracket += 1
        elif ch == "]":
            bracket = max(0, bracket - 1)
        elif ch == "<" and paren == 0 and bracket == 0:
            angle += 1
        elif ch == ">" and paren == 0 and bracket == 0:
            angle = max(0, angle - 1)
        elif ch == ";" and paren == 0 and bracket == 0:
            return None
        elif ch == "{" and paren == 0 and bracket == 0 and angle == 0:
            return index
    return None


def _expression_end_line(masked: str, start: int) -> int:
    paren = bracket = brace = 0
    for index in range(start, len(masked)):
        ch = masked[index]
        if ch in "([":
            if ch == "(":
                paren += 1
            else:
                bracket += 1
        elif ch in ")]":
            if ch == ")":
                paren = max(0, paren - 1)
            else:
                bracket = max(0, bracket - 1)
        elif ch == "{":
            brace += 1
        elif ch == "}":
            if brace == 0 and paren == 0 and bracket == 0:
                return _line_of_offset(masked, index)
            brace = max(0, brace - 1)
        elif ch == ";" and paren == 0 and bracket == 0 and brace == 0:
            return _line_of_offset(masked, index)
    return _line_of_offset(masked, max(0, len(masked) - 1))


def _signature_from_slice(source: str, start: int, end: int) -> str:
    text = source[start:end]
    text = re.sub(r"\s+", " ", text).strip()
    text = text.rstrip("{").rstrip("=").strip()
    if len(text) > 180:
        text = text[:177].rstrip() + "..."
    return text


_JS_FUNCTION_RE = re.compile(
    r"(?m)^[ \t]*(?P<prefix>(?:export\s+(?:default\s+)?)?(?:declare\s+)?(?:async\s+)?)"
    r"function\s*\*?\s+(?P<name>[A-Za-z_$][\w$]*)\s*\("
)
_JS_CLASS_RE = re.compile(
    r"(?m)^[ \t]*(?P<prefix>(?:export\s+(?:default\s+)?)?(?:declare\s+)?(?:abstract\s+)?)"
    r"class\s+(?P<name>[A-Za-z_$][\w$]*)(?P<tail>[^{]*)\{"
)
_JS_ARROW_RE = re.compile(
    r"(?m)^[ \t]*(?P<prefix>(?:export\s+)?)(?:const|let|var)\s+"
    r"(?P<name>[A-Za-z_$][\w$]*)\s*(?::[^=]+)?=\s*(?:async\s*)?"
    r"(?:\([^)]*\)|[A-Za-z_$][\w$]*)\s*(?::[^=]+)?=>"
)
_JS_FUNC_EXPR_RE = re.compile(
    r"(?m)^[ \t]*(?P<prefix>(?:export\s+)?)(?:const|let|var)\s+"
    r"(?P<name>[A-Za-z_$][\w$]*)\s*(?::[^=]+)?=\s*(?:async\s+)?function\b"
)
_JS_TYPE_RE = re.compile(
    r"(?m)^[ \t]*(?P<prefix>(?:export\s+)?)(?P<kind>interface|type|enum)\s+"
    r"(?P<name>[A-Za-z_$][\w$]*)(?P<tail>[^\n=]*)"
)
_JS_METHOD_RE = re.compile(
    r"(?m)^[ \t]*(?:(?:public|private|protected|static|async|readonly|override|get|set)\s+)*"
    r"(?P<name>[A-Za-z_$][\w$]*)\s*\([^)]*\)\s*(?::[^{;]+)?\{"
)
_JS_IMPORT_RE = re.compile(
    r"(?m)^[ \t]*(?:import\b.*|(?:const|let|var)\s+[^=]+=\s*require\([^)]*\).*)$"
)


def _js_symbols(source: str, language: str) -> list[Symbol]:
    source = _strip_bom(source)
    masked, _ = _mask_non_code(source)
    symbols: list[Symbol] = []
    occupied: set[tuple[int, int]] = set()

    def add_symbol(
        *,
        name: str,
        qualname: str,
        kind: str,
        start_line: int,
        end_line: int,
        signature: str,
        exported: bool,
        docstring: str = "",
    ) -> None:
        if end_line < start_line:
            end_line = start_line
        key = (start_line, end_line)
        if (kind, qualname, key) in occupied:
            return
        occupied.add((kind, qualname, key))
        symbols.append(
            Symbol(
                name=name,
                qualname=qualname,
                kind=kind,
                start_line=start_line,
                end_line=end_line,
                signature=_single_line(signature),
                docstring=docstring,
                language=language,
                exported=exported,
            )
        )

    # Function declarations.
    for match in _JS_FUNCTION_RE.finditer(masked):
        start_idx = match.start()
        brace = _find_next_body_brace(masked, match.end(), len(masked))
        if brace is None:
            continue
        end_idx = _find_matching_brace(masked, brace)
        if end_idx is None:
            end_idx = len(masked) - 1
        start_line = _line_of_offset(source, start_idx)
        end_line = _line_of_offset(source, end_idx)
        prefix = match.group("prefix") or ""
        add_symbol(
            name=match.group("name"),
            qualname=match.group("name"),
            kind="function",
            start_line=start_line,
            end_line=end_line,
            signature=_signature_from_slice(source, start_idx, brace),
            exported="export" in prefix,
        )

    # Arrow functions and function expressions assigned to const/let/var.
    for regex, kind in ((_JS_ARROW_RE, "function"), (_JS_FUNC_EXPR_RE, "function")):
        for match in regex.finditer(masked):
            start_idx = match.start()
            exported = "export" in (match.group("prefix") or "")
            if kind == "function" and regex is _JS_FUNC_EXPR_RE:
                brace = _find_next_body_brace(masked, match.end(), len(masked))
                if brace is None:
                    continue
                end_idx = _find_matching_brace(masked, brace)
                if end_idx is None:
                    end_idx = len(masked) - 1
                sig_end = brace
            else:
                arrow_pos = masked.find("=>", match.end() - 2)
                if arrow_pos < 0:
                    arrow_pos = match.end()
                after = arrow_pos + 2
                while after < len(masked) and masked[after].isspace():
                    after += 1
                if after < len(masked) and masked[after] == "{":
                    brace = after
                    end_idx = _find_matching_brace(masked, brace)
                    if end_idx is None:
                        end_idx = len(masked) - 1
                else:
                    end_idx_offset = _expression_end_line(masked, after)
                    # convert line back to an approximate offset at line end
                    end_idx = (
                        len(masked) - 1
                        if end_idx_offset >= _line_count(source)
                        else _offset_for_line_end(source, end_idx_offset)
                    )
                sig_end = arrow_pos + 2
            add_symbol(
                name=match.group("name"),
                qualname=match.group("name"),
                kind="function",
                start_line=_line_of_offset(source, start_idx),
                end_line=_line_of_offset(source, end_idx),
                signature=_signature_from_slice(source, start_idx, sig_end),
                exported=exported,
            )

    # Classes + methods.
    for match in _JS_CLASS_RE.finditer(masked):
        start_idx = match.start()
        brace = masked.find("{", match.end() - 1)
        if brace < 0:
            continue
        end_idx = _find_matching_brace(masked, brace)
        if end_idx is None:
            end_idx = len(masked) - 1
        class_name = match.group("name")
        start_line = _line_of_offset(source, start_idx)
        end_line = _line_of_offset(source, end_idx)
        add_symbol(
            name=class_name,
            qualname=class_name,
            kind="class",
            start_line=start_line,
            end_line=end_line,
            signature=_signature_from_slice(source, start_idx, brace + 1),
            exported="export" in (match.group("prefix") or ""),
        )
        class_body = masked[brace + 1 : end_idx]
        for method in _JS_METHOD_RE.finditer(class_body):
            # Only direct class members: ignore methods declared inside a
            # nested class, object literal or method body (depth > 0).
            prefix_depth = 0
            for ch in class_body[: method.start()]:
                if ch == "{":
                    prefix_depth += 1
                elif ch == "}":
                    prefix_depth -= 1
            if prefix_depth != 0:
                continue
            name = method.group("name")
            if name in {
                "if",
                "for",
                "while",
                "switch",
                "catch",
                "with",
                "function",
            }:
                continue
            rel_start = brace + 1 + method.start()
            method_brace = brace + 1 + method.end() - 1
            method_end = _find_matching_brace(masked, method_brace)
            if method_end is None:
                method_end = end_idx
            m_start_line = _line_of_offset(source, rel_start)
            m_end_line = _line_of_offset(source, method_end)
            add_symbol(
                name=name,
                qualname=f"{class_name}.{name}",
                kind="method",
                start_line=m_start_line,
                end_line=m_end_line,
                signature=_signature_from_slice(source, rel_start, method_brace),
                exported=False,
            )

    # Interfaces, type aliases and enums.
    for match in _JS_TYPE_RE.finditer(masked):
        start_idx = match.start()
        kind = match.group("kind")
        name = match.group("name")
        start_line = _line_of_offset(source, start_idx)
        if kind in {"interface", "enum"}:
            brace = _find_next_body_brace(masked, match.end(), len(masked))
            if brace is not None:
                end_idx = _find_matching_brace(masked, brace)
                if end_idx is None:
                    end_idx = len(masked) - 1
            else:
                end_idx = _offset_for_line_end(source, start_line)
            sig_end = brace if brace is not None else end_idx
        else:
            # type Foo = ...; can be single or multi-line until semicolon.
            semicolon = masked.find(";", match.end())
            newline_end = masked.find("\n", match.end())
            candidates = [p for p in (semicolon, newline_end, len(masked) - 1) if p >= 0]
            end_idx = min(candidates)
            sig_end = end_idx
        add_symbol(
            name=name,
            qualname=name,
            kind="type" if kind == "type" else kind,
            start_line=start_line,
            end_line=_line_of_offset(source, end_idx),
            signature=_signature_from_slice(source, start_idx, sig_end),
            exported="export" in (match.group("prefix") or ""),
        )

    symbols.sort(key=lambda s: (s.start_line, -s.end_line, s.qualname))
    return symbols


def _offset_for_line_end(source: str, line_no: int) -> int:
    lines = source.splitlines(keepends=True)
    if not lines:
        return 0
    line_no = max(1, min(line_no, len(lines)))
    return min(len(source) - 1, sum(len(line) for line in lines[:line_no]) - 1)


# --- Fallback / generic extraction ------------------------------------------


_GENERIC_DEF_RE = re.compile(
    r"(?m)^[ \t]*(?P<prefix>(?:export\s+|public\s+|private\s+|static\s+|async\s+|pub\s+|fn\s+|func\s+)*)"
    r"(?:(?:def|function|func|fn|class|interface|struct|enum|type)\s+)"
    r"(?P<name>[A-Za-z_][\w]*)\b"
)


def _generic_symbols(source: str, language: str) -> list[Symbol]:
    source = _strip_bom(source)
    symbols: list[Symbol] = []
    lines = source.splitlines()
    for match in _GENERIC_DEF_RE.finditer(source):
        name = match.group("name")
        start_line = _line_of_offset(source, match.start())
        end_line = start_line
        line_text = lines[start_line - 1] if start_line - 1 < len(lines) else ""
        if "{" in line_text:
            masked, _ = _mask_non_code(source)
            brace = masked.find("{", match.start())
            if brace >= 0:
                close = _find_matching_brace(masked, brace)
                if close is not None:
                    end_line = _line_of_offset(source, close)
        symbols.append(
            Symbol(
                name=name,
                qualname=name,
                kind="function",
                start_line=start_line,
                end_line=max(start_line, end_line),
                signature=_single_line(line_text.split("{")[0]),
                language=language,
                exported=True,
            )
        )
    symbols.sort(key=lambda s: (s.start_line, s.end_line, s.qualname))
    return symbols


def _markdown_symbols(source: str) -> list[Symbol]:
    source = _strip_bom(source)
    symbols: list[Symbol] = []
    lines = source.splitlines()
    for index, line in enumerate(lines, start=1):
        match = re.match(r"^(#{1,6})\s+(.+?)\s*$", line)
        if match:
            level = len(match.group(1))
            symbols.append(
                Symbol(
                    name=match.group(2).strip(),
                    qualname=match.group(2).strip(),
                    kind=f"heading{level}",
                    start_line=index,
                    end_line=index,
                    signature=_single_line(line),
                    language="markdown",
                    exported=level <= 2,
                )
            )
    return symbols


def _json_symbols(source: str) -> list[Symbol]:
    source = _strip_bom(source)
    try:
        data = json.loads(source)
    except Exception:
        return []
    symbols: list[Symbol] = []
    if isinstance(data, dict):
        for index, key in enumerate(data.keys(), start=1):
            symbols.append(
                Symbol(
                    name=str(key),
                    qualname=str(key),
                    kind="key",
                    start_line=1,
                    end_line=1,
                    signature=f'"{key}"',
                    language="json",
                    exported=True,
                )
            )
            _ = index
    return symbols


def extract_symbols(source: str, path: str | Path | None = None) -> list[Symbol]:
    """Extract a deterministic symbol table from *source*.

    Raises ``SyntaxError`` for malformed Python (callers implement graceful L3
    fallback).  JS/TS parsing uses a lightweight scanner and never throws.
    """
    source = _strip_bom(source)
    language = detect_language(path)
    if language == "python":
        return _python_symbols(source, path)
    if language in {"javascript", "typescript"}:
        return _js_symbols(source, language)
    if language == "json":
        return _json_symbols(source)
    if language == "markdown":
        return _markdown_symbols(source)
    return _generic_symbols(source, language)


def _symbols_python_lenient(source: str, path: str | Path | None) -> list[Symbol]:
    source = _strip_bom(source)
    try:
        return _python_symbols(source, path)
    except SyntaxError:
        symbols = _generic_symbols(source, "python")
        out: list[Symbol] = []
        lines = source.splitlines()
        for symbol in symbols:
            end_line = symbol.start_line
            indent = _leading_indent(lines[symbol.start_line - 1])
            for index in range(symbol.start_line + 1, len(lines) + 1):
                line = lines[index - 1]
                if not line.strip() or line.lstrip().startswith("#"):
                    continue
                if _leading_indent(line) <= indent and re.match(
                    r"^\s*(?:async\s+)?(?:def|class)\s+", line
                ):
                    break
                end_line = index
            out.append(
                Symbol(
                    name=symbol.name,
                    qualname=symbol.name,
                    kind="function",
                    start_line=symbol.start_line,
                    end_line=end_line,
                    signature=symbol.signature,
                    language="python",
                )
            )
        return out


def find_symbols(symbols: Sequence[Symbol], query: str) -> list[Symbol]:
    wanted = str(query or "").strip()
    if not wanted:
        return []
    # Exact qualified match first.
    exact = [s for s in symbols if s.qualname == wanted]
    if exact:
        return exact
    dotted = wanted.replace("::", ".")
    exact = [s for s in symbols if s.qualname == dotted]
    if exact:
        return exact
    simple = [s for s in symbols if s.name == wanted]
    if simple:
        return simple
    lowered = wanted.lower()
    return [s for s in symbols if s.name.lower() == lowered or s.qualname.lower() == lowered]


def find_symbol(symbols: Sequence[Symbol], query: str) -> Symbol:
    matches = find_symbols(symbols, query)
    if not matches:
        raise SymbolNotFound(f"symbol not found: {query!r}")
    if len(matches) > 1:
        # Prefer the shortest qualified name (usually a top-level definition).
        matches = sorted(matches, key=lambda s: (s.qualname.count("."), s.start_line))
    return matches[0]


# --- Syntax validation ------------------------------------------------------


def validate_syntax(source: str, path: str | Path | None = None) -> str | None:
    """Return a human-readable syntax error or ``None`` when valid."""
    source = _strip_bom(source)
    language = detect_language(path)
    if language == "python":
        try:
            ast.parse(source, filename=str(path or "<memory>"))
        except SyntaxError as exc:
            location = f"line {exc.lineno or '?'}"
            if exc.offset:
                location += f", col {exc.offset}"
            return f"{exc.msg} ({location})"
        return None
    if language in {"javascript", "typescript"}:
        masked, error = _mask_non_code(source)
        if error:
            return error
        stack: list[tuple[str, int]] = []
        pairs = {"(": ")", "[": "]", "{": "}"}
        closers = {v: k for k, v in pairs.items()}
        for index, ch in enumerate(masked):
            if ch in pairs:
                stack.append((ch, index))
            elif ch in closers:
                if not stack or stack[-1][0] != closers[ch]:
                    line = _line_of_offset(source, index)
                    return f"unexpected '{ch}' at line {line}"
                stack.pop()
        if stack:
            opener, index = stack[-1]
            line = _line_of_offset(source, index)
            return f"unclosed '{opener}' from line {line}"
        return None
    if language == "json":
        try:
            json.loads(source)
        except json.JSONDecodeError as exc:
            return f"{exc.msg} (line {exc.lineno}, col {exc.colno})"
    return None


# --- Rendering --------------------------------------------------------------


def _path_label(path: str | Path | None) -> str:
    if path is None:
        return "<memory>"
    return str(path).replace("\\", "/")


def _symbol_indent(symbol: Symbol) -> str:
    depth = symbol.qualname.count(".")
    return "  " * max(0, depth)


def render_l0(
    path: str | Path | None,
    source: str,
    symbols: Sequence[Symbol],
    *,
    max_symbols: int = 120,
) -> str:
    label = _path_label(path)
    lines = [f"L0 {label} ({_line_count(source)} lines)"]
    if not symbols:
        lines.append("  (no symbols)")
        return "\n".join(lines)
    for symbol in symbols[:max_symbols]:
        lines.append(
            f"  L{symbol.start_line}-{symbol.end_line} {symbol.signature} "
            f"[{symbol.kind}]"
        )
    if len(symbols) > max_symbols:
        lines.append(f"  ... +{len(symbols) - max_symbols} more symbols")
    return "\n".join(lines)


def _imports_for(source: str, path: str | Path | None) -> list[tuple[int, str]]:
    source = _strip_bom(source)
    language = detect_language(path)
    if language == "python":
        return _python_imports(source)
    if language in {"javascript", "typescript"}:
        out: list[tuple[int, str]] = []
        for index, line in enumerate(source.splitlines(), start=1):
            stripped = line.strip()
            if _JS_IMPORT_RE.match(line) or stripped.startswith("import "):
                out.append((index, _single_line(stripped, limit=160)))
        return out
    return []


def _preceding_comment(source: str, start_line: int) -> str:
    lines = source.splitlines()
    index = start_line - 2
    if index < 0:
        return ""
    collected: list[str] = []
    while index >= 0 and len(collected) < 4:
        stripped = lines[index].strip()
        if stripped.startswith("//"):
            collected.append(stripped[2:].strip())
        elif stripped.endswith("*/"):
            block: list[str] = []
            while index >= 0:
                current = lines[index].strip()
                block.append(current)
                if current.startswith("/*") or current.startswith("/**"):
                    break
                index -= 1
            text = " ".join(
                re.sub(r"^/\*\*?|\*/$|^\*\s?", "", item).strip()
                for item in reversed(block)
            )
            if text:
                collected.append(text)
            break
        else:
            break
        index -= 1
    return _single_line(" ".join(reversed(collected)), limit=140) if collected else ""


def render_l1(
    path: str | Path | None,
    source: str,
    symbols: Sequence[Symbol],
    *,
    max_symbols: int = 120,
) -> str:
    label = _path_label(path)
    lines = [f"L1 {label} ({_line_count(source)} lines)"]
    imports = _imports_for(source, path)
    if imports:
        lines.append("imports:")
        for line_no, text in imports[:20]:
            lines.append(f"  L{line_no}: {text}")
        if len(imports) > 20:
            lines.append(f"  ... +{len(imports) - 20} more imports")
    lines.append("symbols:")
    if not symbols:
        lines.append("  (no symbols)")
        return "\n".join(lines)
    for symbol in symbols[:max_symbols]:
        prefix = _symbol_indent(symbol)
        lines.append(
            f"  {prefix}L{symbol.start_line}-{symbol.end_line} {symbol.signature} "
            f"[{symbol.kind}]"
        )
        doc = symbol.docstring or _preceding_comment(source, symbol.start_line)
        if doc:
            lines.append(f"    {prefix}\"\"\"{doc}\"\"\"")
    if len(symbols) > max_symbols:
        lines.append(f"  ... +{len(symbols) - max_symbols} more symbols")
    return "\n".join(lines)


def render_l2(
    path: str | Path | None,
    source: str,
    symbol: Symbol,
) -> str:
    label = _path_label(path)
    lines = source.splitlines()
    start = max(1, symbol.start_line)
    end = min(len(lines), symbol.end_line)
    body = "\n".join(lines[start - 1 : end]) if end >= start else ""
    header = (
        f"L2 {label}::{symbol.qualname} "
        f"L{symbol.start_line}-L{symbol.end_line} ({symbol.kind})"
    )
    return f"{header}\n{body}" if body else header


def syntax_error_fallback(
    path: str | Path | None,
    source: str,
    error: str | Exception,
) -> str:
    source = _strip_bom(source)
    label = _path_label(path)
    message = str(error)
    match = re.search(r"line\s+(\d+)", message, flags=re.IGNORECASE)
    line_no = int(match.group(1)) if match else 1
    lines = source.splitlines()
    total = len(lines)
    if total == 0:
        return f"# L3 fallback {label}: syntax error: {_single_line(message)}\n(empty file)"
    line_no = max(1, min(total, line_no))
    start = max(1, line_no - 2)
    end = min(total, line_no + 2)
    out = [
        f"# L3 fallback {label}: {_single_line(message)}",
        f"# showing lines {start}-{end} of {total} (highlight line {line_no})",
    ]
    for index in range(start, end + 1):
        marker = ">>" if index == line_no else "  "
        out.append(f"{marker}{index:4d}: {lines[index - 1]}")
    return "\n".join(out)


def zoom_source(
    source: str,
    path: str | Path | None,
    level: str = "L0",
    symbol: str | None = None,
) -> str:
    """Render *source* at the requested zoom level.

    Malformed Python/JS/TS at L0-L2 degrades gracefully to a bounded raw slice
    around the parse error instead of raising.
    """
    normalized = normalize_level(level)
    source = _strip_bom(source)
    if normalized == "L3":
        return source
    try:
        symbols = extract_symbols(source, path)
    except SyntaxError as exc:
        return syntax_error_fallback(path, source, exc)
    language = detect_language(path)
    if language in {"javascript", "typescript"}:
        error = validate_syntax(source, path)
        if error is not None:
            return syntax_error_fallback(path, source, error)
    if normalized == "L0":
        return render_l0(path, source, symbols)
    if normalized == "L1":
        return render_l1(path, source, symbols)
    # L2
    if not symbol:
        raise ValueError("L2 zoom requires a symbol name")
    queries = [part.strip() for part in re.split(r"[,\n]", symbol) if part.strip()]
    if not queries:
        raise ValueError("L2 zoom requires a symbol name")
    rendered: list[str] = []
    for query in queries:
        target = find_symbol(symbols, query)
        rendered.append(render_l2(path, source, target))
    return "\n\n".join(rendered)
