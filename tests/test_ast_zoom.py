"""Tests for the AST Zoom Lens core (FR-07)."""

from __future__ import annotations

import pytest

from delta_harness.tools.ast_zoom import (
    SymbolNotFound,
    detect_language,
    extract_symbols,
    find_symbol,
    normalize_level,
    validate_syntax,
    zoom_source,
)

PY_SOURCE = '''"""Module docstring."""
import os
from pathlib import Path


@decorator
def public(first: int, second: int = 2) -> str:
    """Doc line for public."""
    return str(first + second)


class Service:
    """Service docs."""

    def run(self, value: int = 1) -> int:
        return value

    async def stop(self) -> None:
        return None


MAX_RETRIES = 3
'''

JS_SOURCE = '''import { x } from "./x";

export function* gen(a) {
  yield a;
}

export const arrow = (x) => {
  return x + 1;
};

export const expr = function (y) {
  return y * 2;
};

export class Widget {
  constructor(name) {
    this.name = name;
  }

  render(value) {
    const inner = () => value;
    return inner();
  }
}

export interface Props {
  title: string;
}

type Id = string | number;
'''

TS_SOURCE = '''export interface User {
  name: string;
}

export type UserId = string | number;

export async function greet(user: User): Promise<string> {
  return `hi ${user.name}`;
}

export class Store {
  private items: User[] = [];

  add(user: User): void {
    this.items.push(user);
  }
}
'''


def test_python_l0_l1_l2_l3_views() -> None:
    l0 = zoom_source(PY_SOURCE, "src/app.py", "L0")
    assert "L0 src/app.py" in l0
    assert "def public(first: int, second: int=2) -> str" in l0
    assert "class Service" in l0
    # Body-only lines must never appear in map views.
    assert "return str(first + second)" not in l0
    assert "return value" not in l0
    assert "MAX_RETRIES" in l0

    l1 = zoom_source(PY_SOURCE, "src/app.py", "L1")
    assert "L1 src/app.py" in l1
    assert "imports:" in l1
    assert "import os" in l1
    assert "from pathlib import Path" in l1
    assert '"""Doc line for public."""' in l1
    assert "def run(self, value: int=1) -> int" in l1
    assert "async def stop(self) -> None" in l1
    assert "return value" not in l1

    l2 = zoom_source(PY_SOURCE, "src/app.py", "L2", "Service.run")
    assert "L2 src/app.py::Service.run" in l2
    assert "def run(self, value: int = 1) -> int:" in l2
    assert "return value" in l2
    assert "return str(first + second)" not in l2

    l3 = zoom_source(PY_SOURCE, "src/app.py", "L3")
    assert l3 == PY_SOURCE

    # Decorator start line is included in the Python symbol range.
    symbols = extract_symbols(PY_SOURCE, "src/app.py")
    public = find_symbol(symbols, "public")
    assert public.start_line == 6
    assert public.end_line == 9
    assert public.kind == "function"
    run = find_symbol(symbols, "Service.run")
    assert run.kind == "method"
    assert run.qualname == "Service.run"


def test_javascript_l0_l1_l2_and_nested_class_methods() -> None:
    l0 = zoom_source(JS_SOURCE, "src/widget.js", "L0")
    assert "function* gen(a)" in l0
    assert "arrow" in l0
    assert "expr" in l0
    assert "class Widget" in l0
    assert "render(value)" in l0
    assert "interface Props" in l0
    assert "type Id" in l0
    assert "return inner();" not in l0

    l1 = zoom_source(JS_SOURCE, "src/widget.js", "L1")
    assert 'import { x } from "./x";' in l1
    assert "symbols:" in l1

    l2 = zoom_source(JS_SOURCE, "src/widget.js", "L2", "Widget.render")
    assert "L2 src/widget.js::Widget.render" in l2
    assert "const inner = () => value;" in l2
    assert "return inner();" in l2
    assert "this.name = name" not in l2

    nested = extract_symbols(JS_SOURCE, "src/widget.js")
    names = {symbol.qualname for symbol in nested}
    assert "Widget.constructor" in names
    assert "Widget.render" in names
    assert "Widget.inner" not in names

    nested_class = '''class Outer {
  method() {
    class Inner {
      innerMethod() {
        return 1;
      }
    }
    return new Inner();
  }
}
'''
    classes = extract_symbols(nested_class, "nested.js")
    quals = {symbol.qualname for symbol in classes}
    assert "Outer" in quals
    assert "Outer.method" in quals
    assert "Inner" in quals
    assert "Inner.innerMethod" in quals
    assert "Outer.innerMethod" not in quals


def test_typescript_l1_l2_and_validation() -> None:
    l1 = zoom_source(TS_SOURCE, "src/user.ts", "L1")
    assert "interface User" in l1
    assert "type UserId" in l1
    assert "async function greet(user: User): Promise<string>" in l1
    assert "class Store" in l1
    assert "add(user: User): void" in l1

    l2 = zoom_source(TS_SOURCE, "src/user.ts", "L2", "greet")
    assert "return `hi ${user.name}`;" in l2
    assert "Store" not in l2

    l2_method = zoom_source(TS_SOURCE, "src/user.ts", "L2", "Store.add")
    assert "this.items.push(user);" in l2_method
    assert "return `hi ${user.name}`;" not in l2_method

    assert validate_syntax(TS_SOURCE, "src/user.ts") is None
    broken = "export function f(x: number {\n  return x;\n}\n"
    error = validate_syntax(broken, "src/user.ts")
    assert error is not None
    assert "line" in error


def test_python_parse_error_degrades_to_line_numbered_fallback() -> None:
    broken = (
        "def ok():\n"
        "    return 1\n"
        "\n"
        "def broken(:\n"
        "    return 2\n"
    )
    for level in ("L0", "L1", "L2"):
        rendered = zoom_source(broken, "src/bad.py", level, "ok")
        assert rendered.startswith("# L3 fallback src/bad.py:")
        assert "highlight line 4" in rendered
        assert ">>   4:" in rendered
        # Only a bounded slice around the error is included.
        assert len(rendered.splitlines()) < len(broken.splitlines()) + 4
    assert zoom_source(broken, "src/bad.py", "L3") == broken


def test_javascript_parse_error_degrades_to_line_numbered_fallback() -> None:
    broken = (
        "export function ok() {\n"
        "  return 1;\n"
        "}\n"
        "export function broken() {\n"
        '  const value = "oops;\n'
        "  return value;\n"
        "}\n"
    )
    rendered = zoom_source(broken, "src/bad.js", "L0")
    assert rendered.startswith("# L3 fallback src/bad.js:")
    assert "unterminated string at line 5" in rendered
    assert "highlight line 5" in rendered
    assert ">>   5:" in rendered
    assert zoom_source(broken, "src/bad.js", "L3") == broken


def test_validate_syntax_rejects_common_js_errors() -> None:
    assert validate_syntax("const x = 1;\n", "a.js") is None
    assert validate_syntax("function f() {\n  return 1;\n", "a.js") is not None
    assert validate_syntax("const x = 'unterminated;\n", "a.js") is not None
    assert validate_syntax("/* never closed\nconst x = 1;", "a.js") is not None
    assert validate_syntax("const re = /abc;\n", "a.js") is not None
    assert validate_syntax("if (x) { }\n}", "a.js") is not None
    assert validate_syntax("def broken(:\n", "a.py") is not None
    assert validate_syntax("function ok() { return 1; }", "a.ts") is None
    assert validate_syntax('{"a": 1}', "a.json") is None
    assert validate_syntax('{"a": }', "a.json") is not None


def test_load_levels_languages_and_symbol_lookup_edges() -> None:
    assert normalize_level(None) == "L0"
    assert normalize_level(2) == "L2"
    assert normalize_level(" l1 ") == "L1"
    with pytest.raises(ValueError):
        normalize_level("L9")
    with pytest.raises(ValueError):
        normalize_level(True)

    assert detect_language("a.py") == "python"
    assert detect_language("a.jsx") == "javascript"
    assert detect_language("a.ts") == "typescript"
    assert detect_language("a.md") == "markdown"
    assert detect_language("a.txt") == "text"

    with pytest.raises(SymbolNotFound):
        find_symbol(extract_symbols("x = 1\n", "a.py"), "missing")

    with pytest.raises(ValueError):
        zoom_source(PY_SOURCE, "src/app.py", "L2")

    multi = zoom_source(PY_SOURCE, "src/app.py", "L2", "public, Service.stop")
    assert "def public" in multi
    assert "async def stop" in multi

    markdown = "# Title\n\n## Child\n"
    headings = extract_symbols(markdown, "README.md")
    assert [symbol.kind for symbol in headings] == ["heading1", "heading2"]
