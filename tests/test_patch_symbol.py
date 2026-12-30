"""Tests for the symbol-targeted patch tool (FR-07)."""

from __future__ import annotations

import copy
import re
import sqlite3
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

from delta_harness.compiler.vault import LocalTokenVault
from delta_harness.config import load_config
from delta_harness.ledger import db, file_ledger
from delta_harness.tools import ToolConfirmationDenied, ToolDenied, ToolError
from delta_harness.tools.path_guard import PathGuard
from delta_harness.tools.patch_symbol import patch_symbol
from delta_harness.tools.read_zoom import read_zoom
from delta_harness.tools.schemas import patch_symbol_schema

CONFIG_PATH = Path(__file__).resolve().parent / "fixtures" / "harness.config.json"
GHP = "ghp_" + "A1b2C3d4E5f6G7h8I9j0K1l2M3n4O5p6Q7r8"
GHP2 = "ghp_" + "B1c2D3e4F5g6H7i8J9k0L1m2N3o4P5q6R7s8"


def make_config() -> dict[str, Any]:
    return copy.deepcopy(load_config(CONFIG_PATH))


def make_vault() -> LocalTokenVault:
    return LocalTokenVault(
        include_repo_git_shas=False, include_lockfile_hashes=False
    )


@pytest.fixture
def workspace(tmp_path: Path) -> Path:
    root = tmp_path / "workspace"
    (root / "src").mkdir(parents=True)
    return root


@pytest.fixture
def guard(workspace: Path) -> PathGuard:
    return PathGuard(workspace, config=make_config())


@pytest.fixture
def ledger(tmp_path: Path) -> Iterator[sqlite3.Connection]:
    path = tmp_path / "ledger.db"
    db.init_ledger_db(path)
    conn = db.connect(path)
    db.insert_session(conn, session_id="S-patch", pinned_prefix_hash="prefix-hash")
    conn.commit()
    try:
        yield conn
    finally:
        conn.close()


def _patch(
    workspace: Path,
    guard: PathGuard,
    path: str,
    symbol: str,
    code: str,
    **kwargs: Any,
) -> str:
    return patch_symbol(
        path,
        symbol,
        code,
        guard=guard,
        vault=kwargs.pop("vault", make_vault()),
        config=make_config(),
        workspace=workspace,
        **kwargs,
    )


def test_python_full_body_decorator_and_nested_helper(workspace: Path, guard: PathGuard) -> None:
    target = workspace / "src" / "app.py"
    target.write_text(
        "from functools import lru_cache\n\n\n"
        "@lru_cache\ndef add(a, b=2):\n"
        "    return a + b\n",
        encoding="utf-8",
    )

    # Body-only replacement keeps the decorator and header.
    result = _patch(
        workspace,
        guard,
        "src/app.py",
        "add",
        "    total = a + b\n    return total\n",
    )
    assert "patched" in result and "::add" in result
    text = target.read_text(encoding="utf-8")
    assert "@lru_cache\ndef add(a, b=2):\n    total = a + b\n    return total\n" in text
    assert text.count("def add") == 1

    # Full declaration without decorator keeps the original decorator.
    _patch(
        workspace,
        guard,
        "src/app.py",
        "add",
        "def add(a, b=2):\n    return (a + b) * 2\n",
    )
    text = target.read_text(encoding="utf-8")
    assert "@lru_cache\ndef add(a, b=2):" in text
    assert "return (a + b) * 2" in text

    # Full declaration with a new decorator replaces the decorated block.
    _patch(
        workspace,
        guard,
        "src/app.py",
        "add",
        "@custom\ndef add(a, b=2):\n    return b - a\n",
    )
    text = target.read_text(encoding="utf-8")
    assert "@custom\ndef add(a, b=2):" in text
    assert "@lru_cache" not in text

    # A body-only snippet that defines a nested helper must not be mistaken
    # for a full declaration of the outer symbol.
    _patch(
        workspace,
        guard,
        "src/app.py",
        "add",
        "    def inner():\n        return a\n    return inner() + b\n",
    )
    text = target.read_text(encoding="utf-8")
    assert "def add(a, b=2):\n    def inner():\n        return a\n    return inner() + b" in text
    assert "@custom\ndef add" in text


def test_python_unified_diff_segment_and_file_line_numbers(
    workspace: Path, guard: PathGuard
) -> None:
    target = workspace / "src" / "diffmod.py"
    target.write_text(
        "def f(x):\n"
        "    return x\n"
        "\n"
        "def g():\n"
        "    return 1\n",
        encoding="utf-8",
    )

    rel_diff = (
        "@@ -1,2 +1,3 @@\n"
        " def f(x):\n"
        "-    return x\n"
        "+    y = x + 1\n"
        "+    return y\n"
    )
    _patch(workspace, guard, "src/diffmod.py", "f", rel_diff)
    text = target.read_text(encoding="utf-8")
    assert "def f(x):\n    y = x + 1\n    return y\n" in text
    assert "def g():\n    return 1\n" in text

    abs_diff = (
        "@@ -5,2 +5,2 @@\n"
        " def g():\n"
        "-    return 1\n"
        "+    return 42\n"
    )
    _patch(workspace, guard, "src/diffmod.py", "g", abs_diff)
    text = target.read_text(encoding="utf-8")
    assert "def g():\n    return 42\n" in text


def test_patch_rejects_syntax_errors_without_touching_file(
    workspace: Path, guard: PathGuard
) -> None:
    py_target = workspace / "src" / "bad.py"
    py_original = "def f():\n    return 1\n"
    py_target.write_text(py_original, encoding="utf-8")
    with pytest.raises(ToolError) as excinfo:
        _patch(workspace, guard, "src/bad.py", "f", "def f():\n    return (\n")
    assert excinfo.value.code == "syntax_error"
    assert py_target.read_text(encoding="utf-8") == py_original

    js_target = workspace / "src" / "bad.js"
    js_original = "function f() {\n  return 1;\n}\n"
    js_target.write_text(js_original, encoding="utf-8")
    with pytest.raises(ToolError) as jsexc:
        _patch(workspace, guard, "src/bad.js", "f", "return (;")
    assert jsexc.value.code == "syntax_error"
    assert js_target.read_text(encoding="utf-8") == js_original

    # Invalid diff coordinates leave the file untouched.
    with pytest.raises(ToolError) as diffexc:
        _patch(
            workspace,
            guard,
            "src/bad.js",
            "f",
            "@@ -1,2 +1,2 @@\n function f() {\n-  return 999;\n+  return 2;\n",
        )
    assert diffexc.value.code == "invalid_patch"
    assert js_target.read_text(encoding="utf-8") == js_original


def test_javascript_and_typescript_full_body_and_var_patches(
    workspace: Path, guard: PathGuard
) -> None:
    js_target = workspace / "src" / "widget.js"
    js_target.write_text(
        "export function greet(name) {\n"
        '  return "hi " + name;\n'
        "}\n"
        "\n"
        "export const twice = (x) => {\n"
        "  return x * 2;\n"
        "};\n"
        "\n"
        "export class Box {\n"
        "  constructor(v) {\n"
        "    this.v = v;\n"
        "  }\n"
        "\n"
        "  get() {\n"
        "    return this.v;\n"
        "  }\n"
        "}\n",
        encoding="utf-8",
    )

    _patch(
        workspace,
        guard,
        "src/widget.js",
        "greet",
        "export function greet(name) {\n  return `hello ${name}`;\n}\n",
    )
    text = js_target.read_text(encoding="utf-8")
    assert "return `hello ${name}`;" in text

    _patch(workspace, guard, "src/widget.js", "Box.get", "    return this.v + 1;\n")
    text = js_target.read_text(encoding="utf-8")
    assert "  get() {\n    return this.v + 1;\n  }" in text
    assert "return this.v;" not in text

    _patch(
        workspace,
        guard,
        "src/widget.js",
        "twice",
        "export const twice = (x) => {\n  return x * 3;\n};\n",
    )
    text = js_target.read_text(encoding="utf-8")
    assert "return x * 3;" in text

    # A body-only snippet introducing a differently named const must not
    # replace the targeted function declaration.
    _patch(
        workspace,
        guard,
        "src/widget.js",
        "greet",
        "const helper = () => name;\nreturn helper().toUpperCase();\n",
    )
    text = js_target.read_text(encoding="utf-8")
    assert "export function greet(name) {" in text
    assert "const helper = () => name;" in text
    assert "return helper().toUpperCase();" in text

    ts_target = workspace / "src" / "store.ts"
    ts_target.write_text(
        "export class Store {\n"
        "  private items: string[] = [];\n"
        "\n"
        "  add(item: string): void {\n"
        "    this.items.push(item);\n"
        "  }\n"
        "}\n"
        "\n"
        "export function count(items: string[]): number {\n"
        "  return items.length;\n"
        "}\n",
        encoding="utf-8",
    )
    _patch(
        workspace,
        guard,
        "src/store.ts",
        "Store.add",
        "  add(item: string): void {\n    this.items.push(item);\n"
        '    console.log("added");\n  }\n',
    )
    text = ts_target.read_text(encoding="utf-8")
    assert 'console.log("added");' in text
    assert "export function count(items: string[]): number" in text

    _patch(
        workspace,
        guard,
        "src/store.ts",
        "count",
        "return items.length * 2;",
    )
    text = ts_target.read_text(encoding="utf-8")
    assert "  return items.length * 2;" in text


def test_patch_symbol_restores_only_target_vault_placeholders(
    workspace: Path, guard: PathGuard
) -> None:
    vault = make_vault()
    target = workspace / "src" / "secret.py"
    other = workspace / "src" / "other.py"
    target.write_text(
        f'TOKEN = "{GHP}"\n\n\ndef get():\n    return TOKEN\n',
        encoding="utf-8",
    )
    other.write_text(f'SECOND = "{GHP2}"\n', encoding="utf-8")
    scrubbed_target = vault.scrub(target.read_text(encoding="utf-8"), origin_path=target)
    scrubbed_other = vault.scrub(other.read_text(encoding="utf-8"), origin_path=other)
    target_placeholder = re.search(r"\[SEC_\d+\]", scrubbed_target.text)
    other_placeholder = re.search(r"\[SEC_\d+\]", scrubbed_other.text)
    assert target_placeholder is not None and other_placeholder is not None
    assert target_placeholder.group(0) != other_placeholder.group(0)

    # Same-origin placeholder is restored on write.
    _patch(
        workspace,
        guard,
        "src/secret.py",
        "get",
        f'def get():\n    return "{target_placeholder.group(0)}"\n',
        vault=vault,
    )
    saved = target.read_text(encoding="utf-8")
    assert f'return "{GHP}"' in saved

    # Placeholder from another origin is refused and the file stays intact.
    before = target.read_text(encoding="utf-8")
    with pytest.raises(ToolError) as excinfo:
        _patch(
            workspace,
            guard,
            "src/secret.py",
            "get",
            f'def get():\n    return "{other_placeholder.group(0)}"\n',
            vault=vault,
        )
    assert excinfo.value.code == "write_back_violation"
    assert target.read_text(encoding="utf-8") == before


def test_patch_symbol_path_guard_and_protected_confirmation(
    workspace: Path, guard: PathGuard
) -> None:
    env_file = workspace / ".env"
    env_file.write_text("TOKEN=dummy\n", encoding="utf-8")
    with pytest.raises(ToolDenied) as denied:
        _patch(workspace, guard, ".env", "TOKEN", "TOKEN=other")
    assert denied.value.code == "path_denied"
    assert env_file.read_text(encoding="utf-8") == "TOKEN=dummy\n"

    protected = workspace / ".github" / "scripts" / "tool.py"
    protected.parent.mkdir(parents=True)
    protected.write_text("def f():\n    return 1\n", encoding="utf-8")

    prompts: list[str] = []

    def deny(prompt: str) -> bool:
        prompts.append(prompt)
        return False

    with pytest.raises(ToolConfirmationDenied):
        _patch(
            workspace,
            guard,
            ".github/scripts/tool.py",
            "f",
            "def f():\n    return 2\n",
            confirm_fn=deny,
        )
    assert prompts and "Protected path requires manual confirmation" in prompts[0]
    assert "patch symbol f" in prompts[0]
    assert protected.read_text(encoding="utf-8") == "def f():\n    return 1\n"

    approved = _patch(
        workspace,
        guard,
        ".github/scripts/tool.py",
        "f",
        "def f():\n    return 2\n",
        confirm_fn=lambda _prompt: True,
    )
    assert "patched" in approved
    assert protected.read_text(encoding="utf-8") == "def f():\n    return 2\n"


def test_patch_symbol_argument_errors(workspace: Path, guard: PathGuard) -> None:
    target = workspace / "src" / "a.py"
    target.write_text("def f():\n    return 1\n", encoding="utf-8")
    with pytest.raises(ToolError) as empty_symbol:
        _patch(workspace, guard, "src/a.py", "  ", "return 2")
    assert empty_symbol.value.code == "invalid_arguments"

    with pytest.raises(ToolError) as empty_code:
        _patch(workspace, guard, "src/a.py", "f", "   ")
    assert empty_code.value.code == "invalid_arguments"

    with pytest.raises(ToolError) as missing:
        _patch(workspace, guard, "src/a.py", "nope", "return 2")
    assert missing.value.code == "symbol_not_found"

    # JS body-only patch requires a braced body.
    arrow = workspace / "src" / "arrow.js"
    arrow.write_text("export const f = (x) => x + 1;\n", encoding="utf-8")
    with pytest.raises(ToolError) as no_braces:
        _patch(workspace, guard, "src/arrow.js", "f", "return x + 2;")
    assert no_braces.value.code == "invalid_arguments"


def test_patch_symbol_schema_documents_whole_body_replacement() -> None:
    schema = patch_symbol_schema()
    description = schema["description"].lower()
    param = schema["parameters"]["properties"]["new_code_or_diff"][
        "description"
    ].lower()
    for text in (description, param):
        assert "entire body" in text
        assert "unified diff" in text
        assert "replace_text" in text
    assert "def/class" in param


def test_patch_symbol_returns_removed_and_added_lines(
    workspace: Path, guard: PathGuard
) -> None:
    py_target = workspace / "src" / "pricing.py"
    py_target.write_text(
        "def apply_tax(amount, rate):\n"
        "    subtotal = amount * rate\n"
        "    return subtotal\n",
        encoding="utf-8",
    )
    py_result = _patch(
        workspace,
        guard,
        "src/pricing.py",
        "apply_tax",
        "subtotal = amount * (1 + rate)\nreturn subtotal\n",
    )
    assert "patched src/pricing.py::apply_tax" in py_result
    assert "-    subtotal = amount * rate" in py_result
    assert "+    subtotal = amount * (1 + rate)" in py_result
    assert "subtotal = amount * (1 + rate)" in py_target.read_text(encoding="utf-8")

    js_target = workspace / "src" / "timer.js"
    js_target.write_text(
        "export function remainingMs(total, elapsed) {\n"
        "  const left = total - elapsed;\n"
        "  return left;\n"
        "}\n",
        encoding="utf-8",
    )
    js_result = _patch(
        workspace,
        guard,
        "src/timer.js",
        "remainingMs",
        "const left = Math.max(0, total - elapsed);\nreturn left;\n",
    )
    assert "-  const left = total - elapsed;" in js_result
    assert "+  const left = Math.max(0, total - elapsed);" in js_result


def test_patch_symbol_rejects_body_only_dropping_control_flow(
    workspace: Path, guard: PathGuard
) -> None:
    py_target = workspace / "src" / "ledger_rules.py"
    py_original = (
        "def compute_balance(entries):\n"
        "    if not entries:\n"
        '        raise ValueError("entries required")\n'
        "    return sum(entries)\n"
    )
    py_target.write_text(py_original, encoding="utf-8")
    with pytest.raises(ToolError) as excinfo:
        _patch(
            workspace,
            guard,
            "src/ledger_rules.py",
            "compute_balance",
            "entries = list(entries)\nprint(len(entries))\n",
        )
    assert excinfo.value.code == "invalid_patch"
    message = str(excinfo.value).lower()
    assert "diff" in message and "full declaration" in message
    assert py_target.read_text(encoding="utf-8") == py_original

    gen_target = workspace / "src" / "stream.py"
    gen_original = (
        "def emit_items(values):\n"
        "    for value in values:\n"
        "        yield value * 2\n"
    )
    gen_target.write_text(gen_original, encoding="utf-8")
    with pytest.raises(ToolError) as gen_exc:
        _patch(
            workspace,
            guard,
            "src/stream.py",
            "emit_items",
            "items = list(values)\nprint(items)\n",
        )
    assert gen_exc.value.code == "invalid_patch"
    assert "diff" in str(gen_exc.value).lower()
    assert gen_target.read_text(encoding="utf-8") == gen_original

    # A replacement that still has a return statement is accepted.
    _patch(
        workspace,
        guard,
        "src/ledger_rules.py",
        "compute_balance",
        "return sum(entries)\n",
    )
    assert "return sum(entries)" in py_target.read_text(encoding="utf-8")

    ts_target = workspace / "src" / "scoring.ts"
    ts_original = (
        "export function score(item: number): number {\n"
        "  if (item < 0) {\n"
        '    throw new Error("negative");\n'
        "  }\n"
        "  return item * 10;\n"
        "}\n"
    )
    ts_target.write_text(ts_original, encoding="utf-8")
    with pytest.raises(ToolError) as ts_exc:
        _patch(workspace, guard, "src/scoring.ts", "score", "console.log(item);\n")
    assert ts_exc.value.code == "invalid_patch"
    assert "diff" in str(ts_exc.value).lower()
    assert "full declaration" in str(ts_exc.value).lower()
    assert ts_target.read_text(encoding="utf-8") == ts_original

    js_throw_target = workspace / "src" / "validate.js"
    js_throw_original = (
        "export function validateCount(count) {\n"
        "  if (count < 0) {\n"
        '    throw new RangeError("count");\n'
        "  }\n"
        "}\n"
    )
    js_throw_target.write_text(js_throw_original, encoding="utf-8")
    with pytest.raises(ToolError) as throw_exc:
        _patch(
            workspace,
            guard,
            "src/validate.js",
            "validateCount",
            "console.log(count);\n",
        )
    assert throw_exc.value.code == "invalid_patch"
    assert js_throw_target.read_text(encoding="utf-8") == js_throw_original

    method_target = workspace / "src" / "queue.js"
    method_original = (
        "export class RingBuffer {\n"
        "  peek() {\n"
        "    return this.items[0];\n"
        "  }\n"
        "}\n"
    )
    method_target.write_text(method_original, encoding="utf-8")
    with pytest.raises(ToolError) as method_exc:
        _patch(
            workspace,
            guard,
            "src/queue.js",
            "RingBuffer.peek",
            "this.items.shift();\n",
        )
    assert method_exc.value.code == "invalid_patch"
    assert "full declaration" in str(method_exc.value).lower()
    assert method_target.read_text(encoding="utf-8") == method_original


def test_patch_symbol_keyword_scan_ignores_strings_and_comments(
    workspace: Path, guard: PathGuard
) -> None:
    py_target = workspace / "src" / "banner.py"
    py_target.write_text(
        "def announce(text):\n"
        '    label = "raise the return flag"\n'
        "    # yield is only mentioned here\n"
        "    print(label, text)\n",
        encoding="utf-8",
    )
    _patch(
        workspace,
        guard,
        "src/banner.py",
        "announce",
        "print(text.upper())\n",
    )
    assert "print(text.upper())" in py_target.read_text(encoding="utf-8")

    js_target = workspace / "src" / "banner.js"
    js_target.write_text(
        "export function announce(label) {\n"
        '  const note = "return later";\n'
        "  // throw is only mentioned here\n"
        "  console.log(note, label);\n"
        "}\n",
        encoding="utf-8",
    )
    _patch(
        workspace,
        guard,
        "src/banner.js",
        "announce",
        "console.log(label.toUpperCase());\n",
    )
    assert "console.log(label.toUpperCase());" in js_target.read_text(encoding="utf-8")


def test_patch_symbol_syncs_file_ledger_and_invalidates_visibility(
    workspace: Path, guard: PathGuard, ledger: sqlite3.Connection
) -> None:
    target = workspace / "src" / "app.py"
    target.write_text(
        "def first():\n    a = 1\n    return a\n\n\ndef second():\n    return 2\n",
        encoding="utf-8",
    )
    vault = make_vault()
    config = make_config()
    read_zoom(
        "src/app.py",
        "L2",
        "first",
        guard=guard,
        vault=vault,
        conn=ledger,
        session_id="S-patch",
        config=config,
        workspace=workspace,
    )
    before = ledger.execute(
        "SELECT * FROM file_ledger WHERE session_id = 'S-patch'"
    ).fetchone()
    assert before["visible_line_ranges"] == "L1-3"
    assert before["in_active_context"] == 1

    _patch(
        workspace,
        guard,
        "src/app.py",
        "first",
        "def first():\n    return 99\n",
        vault=vault,
        conn=ledger,
        session_id="S-patch",
        epoch_number=1,
    )
    updated_text = target.read_bytes().decode("utf-8")
    row = ledger.execute(
        "SELECT * FROM file_ledger WHERE session_id = 'S-patch'"
    ).fetchone()
    assert row["content_sha256"] == file_ledger.hash_text(updated_text)
    assert row["zoom_level"] == "L2"
    assert row["visible_line_ranges"] == ""
    assert row["in_active_context"] == 0

    # The next L2 read must resend content, not return a bare [REF:].
    again = read_zoom(
        "src/app.py",
        "L2",
        "first",
        guard=guard,
        vault=vault,
        conn=ledger,
        session_id="S-patch",
        config=config,
        workspace=workspace,
    )
    assert "return 99" in again
    assert "[REF:" not in again


def test_patch_symbol_preserves_utf8_bom_for_python_full_body_and_diff(
    workspace: Path, guard: PathGuard, ledger: sqlite3.Connection
) -> None:
    target = workspace / "src" / "bom_add.py"
    original = "\ufeffdef add(a, b):\n    return a + b\n"
    target.write_bytes(original.encode("utf-8"))

    _patch(
        workspace,
        guard,
        "src/bom_add.py",
        "add",
        "def add(a, b):\n    return a - b\n",
        conn=ledger,
        session_id="S-patch",
        epoch_number=1,
    )
    raw = target.read_bytes()
    assert raw.startswith(b"\xef\xbb\xbf")
    text = raw.decode("utf-8")
    assert text.count("\ufeff") == 1
    assert "return a - b" in text
    row = ledger.execute(
        "SELECT * FROM file_ledger WHERE session_id = 'S-patch'"
    ).fetchone()
    assert row["content_sha256"] == file_ledger.hash_text(text)
    assert row["visible_line_ranges"] == ""

    _patch(
        workspace,
        guard,
        "src/bom_add.py",
        "add",
        "    return a * b\n",
        conn=ledger,
        session_id="S-patch",
        epoch_number=1,
    )
    raw = target.read_bytes()
    assert raw.startswith(b"\xef\xbb\xbf")
    text = raw.decode("utf-8")
    assert text.count("\ufeff") == 1
    assert "return a * b" in text

    diff = (
        "@@ -1,2 +1,2 @@\n"
        " def add(a, b):\n"
        "-    return a * b\n"
        "+    return a + b\n"
    )
    _patch(
        workspace,
        guard,
        "src/bom_add.py",
        "add",
        diff,
        conn=ledger,
        session_id="S-patch",
        epoch_number=1,
    )
    raw = target.read_bytes()
    assert raw.startswith(b"\xef\xbb\xbf")
    text = raw.decode("utf-8")
    assert text.count("\ufeff") == 1
    assert text == "\ufeffdef add(a, b):\n    return a + b\n"
    row = ledger.execute(
        "SELECT * FROM file_ledger WHERE session_id = 'S-patch'"
    ).fetchone()
    assert row["content_sha256"] == file_ledger.hash_text(text)


def test_patch_symbol_preserves_utf8_bom_for_javascript(
    workspace: Path, guard: PathGuard, ledger: sqlite3.Connection
) -> None:
    target = workspace / "src" / "bom_ping.js"
    original = '\ufeffexport function ping() {\n  return "pong";\n}\n'
    target.write_bytes(original.encode("utf-8"))

    result = _patch(
        workspace,
        guard,
        "src/bom_ping.js",
        "ping",
        'return "pong2";',
        conn=ledger,
        session_id="S-patch",
        epoch_number=1,
    )
    assert "patched src/bom_ping.js::ping" in result
    raw = target.read_bytes()
    assert raw.startswith(b"\xef\xbb\xbf")
    text = raw.decode("utf-8")
    assert text.count("\ufeff") == 1
    assert 'return "pong2";' in text
    assert 'return "pong";' not in text
    row = ledger.execute(
        "SELECT * FROM file_ledger WHERE session_id = 'S-patch'"
    ).fetchone()
    assert row["content_sha256"] == file_ledger.hash_text(text)
