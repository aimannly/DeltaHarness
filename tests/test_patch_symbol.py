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

CONFIG_PATH = Path(__file__).resolve().parents[1] / "harness.config.json"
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
