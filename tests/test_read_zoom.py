"""Tests for the ``read_zoom`` tool (FR-07)."""

from __future__ import annotations

import copy
import sqlite3
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

from delta_harness.compiler.vault import LocalTokenVault
from delta_harness.config import load_config
from delta_harness.ledger import db, file_ledger
from delta_harness.tools import ToolDenied, ToolError
from delta_harness.tools.path_guard import PathGuard
from delta_harness.tools.read_zoom import read_zoom

CONFIG_PATH = Path(__file__).resolve().parent / "fixtures" / "harness.config.json"
GHP = "ghp_" + "A1b2C3d4E5f6G7h8I9j0K1l2M3n4O5p6Q7r8"


def make_config(**overrides: Any) -> dict[str, Any]:
    config = copy.deepcopy(load_config(CONFIG_PATH))
    for key, value in overrides.items():
        config[key] = value
    return config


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
def ledger(tmp_path: Path) -> Iterator[sqlite3.Connection]:
    path = tmp_path / "ledger.db"
    db.init_ledger_db(path)
    conn = db.connect(path)
    for session_id in ("S-zoom", "S-vis", "S-sec", "S-bad", "S-rcpt"):
        db.insert_session(
            conn, session_id=session_id, pinned_prefix_hash="prefix-hash"
        )
    conn.commit()
    try:
        yield conn
    finally:
        conn.close()


@pytest.fixture
def guard(workspace: Path) -> PathGuard:
    return PathGuard(workspace, config=make_config())


TWO_FUNCS = (
    "def first():\n"
    "    a = 1\n"
    "    return a\n"
    "\n"
    "def second():\n"
    "    b = 2\n"
    "    return b\n"
)


def test_read_zoom_l0_l1_l2_l3_and_ledger_visibility(
    workspace: Path, ledger: sqlite3.Connection, guard: PathGuard
) -> None:
    target = workspace / "src" / "app.py"
    target.write_text(TWO_FUNCS, encoding="utf-8")
    vault = make_vault()
    config = make_config()

    l0 = read_zoom(
        "src/app.py",
        "L0",
        guard=guard,
        vault=vault,
        conn=ledger,
        session_id="S-zoom",
        config=config,
        workspace=workspace,
    )
    assert l0.startswith("L0 ") and "app.py" in l0.splitlines()[0]
    assert "def first()" in l0
    assert "return a" not in l0
    row = ledger.execute(
        "SELECT * FROM file_ledger WHERE session_id = 'S-zoom'"
    ).fetchone()
    assert row["zoom_level"] == "L0"
    assert row["visible_line_ranges"] == ""
    assert row["in_active_context"] == 1

    # Repeating a map view must never be answered with a [REF:] pointer.
    l0_again = read_zoom(
        "src/app.py",
        "L0",
        guard=guard,
        vault=vault,
        conn=ledger,
        session_id="S-zoom",
        config=config,
        workspace=workspace,
    )
    assert l0_again.startswith("L0 ") and "app.py" in l0_again.splitlines()[0]
    assert "[REF:" not in l0_again

    l1 = read_zoom(
        "src/app.py",
        "L1",
        guard=guard,
        vault=vault,
        conn=ledger,
        session_id="S-zoom",
        config=config,
        workspace=workspace,
    )
    assert l1.startswith("L1 ") and "app.py" in l1.splitlines()[0]
    assert "symbols:" in l1
    assert "return a" not in l1

    l2 = read_zoom(
        "src/app.py",
        "L2",
        "first",
        guard=guard,
        vault=vault,
        conn=ledger,
        session_id="S-zoom",
        config=config,
        workspace=workspace,
    )
    assert l2.startswith("L2 ") and "::first" in l2
    assert "return a" in l2
    assert "return b" not in l2
    row = ledger.execute(
        "SELECT * FROM file_ledger WHERE session_id = 'S-zoom'"
    ).fetchone()
    assert row["zoom_level"] == "L2"
    assert row["visible_line_ranges"] == "L1-3"

    # Same covered symbol range is now a cache-friendly ref.
    again = read_zoom(
        "src/app.py",
        "L2",
        "first",
        guard=guard,
        vault=vault,
        conn=ledger,
        session_id="S-zoom",
        config=config,
        workspace=workspace,
    )
    assert again == f"[REF:{row['file_id']}#L1-3 | unchanged]"

    # A disjoint symbol range resends its body and merges visible ranges.
    second = read_zoom(
        "src/app.py",
        "L2",
        "second",
        guard=guard,
        vault=vault,
        conn=ledger,
        session_id="S-zoom",
        config=config,
        workspace=workspace,
    )
    assert second.startswith("L2 ") and "::second" in second
    assert "return b" in second
    row = ledger.execute(
        "SELECT * FROM file_ledger WHERE session_id = 'S-zoom'"
    ).fetchone()
    assert row["visible_line_ranges"] == "L1-3,L5-7"

    # Full L3 read is not replaced by a ref for map-only visibility.
    full = read_zoom(
        "src/app.py",
        "L3",
        guard=guard,
        vault=vault,
        conn=ledger,
        session_id="S-zoom",
        config=config,
        workspace=workspace,
    )
    assert full.replace("\r\n", "\n") == TWO_FUNCS
    ref = read_zoom(
        "src/app.py",
        "L3",
        guard=guard,
        vault=vault,
        conn=ledger,
        session_id="S-zoom",
        config=config,
        workspace=workspace,
    )
    assert ref.startswith(f"[REF:{row['file_id']}#L1-7 | unchanged]")


def test_read_zoom_l0_then_full_read_not_ref(
    workspace: Path, ledger: sqlite3.Connection, guard: PathGuard
) -> None:
    target = workspace / "src" / "app.py"
    target.write_text(TWO_FUNCS, encoding="utf-8")
    vault = make_vault()
    config = make_config()

    read_zoom(
        "src/app.py",
        "L0",
        guard=guard,
        vault=vault,
        conn=ledger,
        session_id="S-vis",
        config=config,
        workspace=workspace,
    )
    full = read_zoom(
        "src/app.py",
        "L3",
        guard=guard,
        vault=vault,
        conn=ledger,
        session_id="S-vis",
        config=config,
        workspace=workspace,
    )
    assert full.replace("\r\n", "\n") == TWO_FUNCS
    row = ledger.execute(
        "SELECT * FROM file_ledger WHERE session_id = 'S-vis'"
    ).fetchone()
    assert row["visible_line_ranges"] == "L1-7"
    assert row["zoom_level"] == "L3"


def test_read_zoom_scrubs_secrets_and_persists_only_scrubbed(
    workspace: Path, ledger: sqlite3.Connection, guard: PathGuard
) -> None:
    target = workspace / "src" / "secret.py"
    source = f'TOKEN = "{GHP}"\n\n\ndef get():\n    return TOKEN\n'
    target.write_text(source, encoding="utf-8")
    vault = make_vault()
    config = make_config()

    result = read_zoom(
        "src/secret.py",
        "L3",
        guard=guard,
        vault=vault,
        conn=ledger,
        session_id="S-sec",
        config=config,
        workspace=workspace,
    )
    assert GHP not in result
    assert "[SEC_01]" in result
    blob = ledger.execute(
        "SELECT content_scrubbed FROM file_blobs WHERE session_id = 'S-sec'"
    ).fetchone()
    assert blob is not None
    assert GHP not in blob["content_scrubbed"]
    assert "[SEC_01]" in blob["content_scrubbed"]


def test_read_zoom_path_guard_denies_secret_file(
    workspace: Path, guard: PathGuard
) -> None:
    (workspace / ".env").write_text("API_KEY=dummy\n", encoding="utf-8")
    with pytest.raises(ToolDenied) as excinfo:
        read_zoom(
            ".env",
            "L3",
            guard=guard,
            vault=make_vault(),
            config=make_config(),
            workspace=workspace,
        )
    assert excinfo.value.code == "path_denied"


def test_read_zoom_l2_multi_symbol_records_exact_union_ranges(
    workspace: Path, ledger: sqlite3.Connection, guard: PathGuard
) -> None:
    lines: list[str] = []
    for i in range(1, 10):
        lines.append(f"# filler {i:03d}")
    lines.append("def func_a():")  # line 10
    lines.append("    total = 0")  # line 11
    for i in range(12, 20):
        lines.append(f"    total += {i}")
    lines.append("    return total")  # line 20
    for i in range(21, 80):
        lines.append(f"# spacer {i:03d}")
    lines.append("def func_b():")  # line 80
    lines.append("    total = 0")  # line 81
    for i in range(82, 90):
        lines.append(f"    total += {i}")
    lines.append("    return total")  # line 90
    for i in range(91, 101):
        lines.append(f"# tail {i:03d}")
    assert len(lines) == 100
    source = "\n".join(lines) + "\n"
    target = workspace / "src" / "app.py"
    target.write_text(source, encoding="utf-8")
    vault = make_vault()
    config = make_config()

    first = read_zoom(
        "src/app.py",
        "L2",
        "func_a",
        guard=guard,
        vault=vault,
        conn=ledger,
        session_id="S-zoom",
        config=config,
        workspace=workspace,
    )
    assert first.startswith("L2 ") and "::func_a" in first
    row = ledger.execute(
        "SELECT * FROM file_ledger WHERE session_id = 'S-zoom'"
    ).fetchone()
    assert row["visible_line_ranges"] == "L10-20"

    # Adding a disjoint symbol requires all requested ranges to be covered;
    # func_b is not visible yet, so this must render both bodies.
    both = read_zoom(
        "src/app.py",
        "L2",
        "func_a,func_b",
        guard=guard,
        vault=vault,
        conn=ledger,
        session_id="S-zoom",
        config=config,
        workspace=workspace,
    )
    assert both.startswith("L2 ")
    assert "::func_a" in both and "::func_b" in both
    row = ledger.execute(
        "SELECT * FROM file_ledger WHERE session_id = 'S-zoom'"
    ).fetchone()
    assert row["visible_line_ranges"] == "L10-20,L80-90"

    again = read_zoom(
        "src/app.py",
        "L2",
        "func_a,func_b",
        guard=guard,
        vault=vault,
        conn=ledger,
        session_id="S-zoom",
        config=config,
        workspace=workspace,
    )
    assert again.startswith(f"[REF:{row['file_id']}#")
    assert "unchanged]" in again
    assert "def func_a" not in again

    subset = read_zoom(
        "src/app.py",
        "L2",
        "func_b",
        guard=guard,
        vault=vault,
        conn=ledger,
        session_id="S-zoom",
        config=config,
        workspace=workspace,
    )
    assert subset.startswith(f"[REF:{row['file_id']}#")
    assert "unchanged]" in subset


def test_read_zoom_malformed_source_falls_back_and_records_no_raw_range(
    workspace: Path, ledger: sqlite3.Connection, guard: PathGuard
) -> None:
    target = workspace / "src" / "bad.py"
    target.write_text(
        "def ok():\n    return 1\n\ndef broken(:\n    return 2\n",
        encoding="utf-8",
    )
    vault = make_vault()
    config = make_config()

    l1 = read_zoom(
        "src/bad.py",
        "L1",
        guard=guard,
        vault=vault,
        conn=ledger,
        session_id="S-bad",
        config=config,
        workspace=workspace,
    )
    assert l1.startswith("# L3 fallback ") and "bad.py:" in l1.splitlines()[0]
    assert ">>   4:" in l1

    l2 = read_zoom(
        "src/bad.py",
        "L2",
        "ok",
        guard=guard,
        vault=vault,
        conn=ledger,
        session_id="S-bad",
        config=config,
        workspace=workspace,
    )
    assert l2.startswith("# L3 fallback ") and "bad.py:" in l2.splitlines()[0]
    row = ledger.execute(
        "SELECT * FROM file_ledger WHERE session_id = 'S-bad'"
    ).fetchone()
    assert row["visible_line_ranges"] == ""
    assert row["zoom_level"] == "L2"


def test_read_zoom_argument_errors(
    workspace: Path, guard: PathGuard
) -> None:
    (workspace / "src" / "a.py").write_text("def f():\n    return 1\n", encoding="utf-8")
    config = make_config()
    with pytest.raises(ToolError) as missing:
        read_zoom(
            "src/a.py",
            "L2",
            guard=guard,
            vault=make_vault(),
            config=config,
            workspace=workspace,
        )
    assert missing.value.code == "invalid_arguments"

    with pytest.raises(ToolError) as bad_level:
        read_zoom(
            "src/a.py",
            "L9",
            guard=guard,
            vault=make_vault(),
            config=config,
            workspace=workspace,
        )
    assert bad_level.value.code == "invalid_arguments"

    with pytest.raises(ToolError) as unknown:
        read_zoom(
            "src/a.py",
            "L2",
            "nope",
            guard=guard,
            vault=make_vault(),
            config=config,
            workspace=workspace,
        )
    assert unknown.value.code == "symbol_not_found"


def test_read_zoom_large_output_becomes_receipt_pointer(
    workspace: Path, ledger: sqlite3.Connection, guard: PathGuard
) -> None:
    target = workspace / "src" / "long.txt"
    target.write_text("\n".join(f"line-{i}" for i in range(1, 10)) + "\n", encoding="utf-8")
    config = make_config(
        tool_output={
            "max_lines_raw": 2,
            "max_bytes_raw": 10_000,
            "receipt_preview_lines": 2,
            "precompile_json_to_tsv": True,
        }
    )
    result = read_zoom(
        "src/long.txt",
        "L3",
        guard=guard,
        vault=make_vault(),
        conn=ledger,
        session_id="S-rcpt",
        config=config,
        workspace=workspace,
    )
    assert result.startswith("[RCPT-01]")
    assert ledger.execute(
        "SELECT COUNT(*) FROM file_registry WHERE session_id = 'S-rcpt'"
    ).fetchone()[0] == 0
    receipt = ledger.execute(
        "SELECT tool_name FROM action_receipts WHERE session_id = 'S-rcpt'"
    ).fetchone()
    assert receipt is not None
    assert receipt["tool_name"] == "read_zoom"


def test_read_zoom_handles_utf8_bom_and_ledger_hash_uses_raw_bytes(
    workspace: Path, ledger: sqlite3.Connection, guard: PathGuard
) -> None:
    target = workspace / "src" / "bom.py"
    source = (
        "def greet(name):\n"
        '    return "hi " + name\n'
        "\n"
        "# trailing comment outside the symbol\n"
    )
    raw_text = "\ufeff" + source
    target.write_bytes(raw_text.encode("utf-8"))
    vault = make_vault()
    config = make_config()

    l0 = read_zoom(
        "src/bom.py",
        "L0",
        guard=guard,
        vault=vault,
        conn=ledger,
        session_id="S-zoom",
        config=config,
        workspace=workspace,
    )
    assert l0.startswith("L0 ")
    assert "def greet" in l0
    assert "# L3 fallback" not in l0
    assert "\ufeff" not in l0

    l1 = read_zoom(
        "src/bom.py",
        "L1",
        guard=guard,
        vault=vault,
        conn=ledger,
        session_id="S-zoom",
        config=config,
        workspace=workspace,
    )
    assert l1.startswith("L1 ")
    assert "greet" in l1
    assert "# L3 fallback" not in l1
    assert "\ufeff" not in l1

    l2 = read_zoom(
        "src/bom.py",
        "L2",
        "greet",
        guard=guard,
        vault=vault,
        conn=ledger,
        session_id="S-zoom",
        config=config,
        workspace=workspace,
    )
    assert l2.startswith("L2 ") and "::greet" in l2
    assert 'return "hi " + name' in l2
    assert "# L3 fallback" not in l2
    assert "\ufeff" not in l2
    row = ledger.execute(
        "SELECT * FROM file_ledger WHERE session_id = 'S-zoom'"
    ).fetchone()
    assert row["visible_line_ranges"] == "L1-2"
    assert row["content_sha256"] == file_ledger.hash_text(raw_text)

    l3 = read_zoom(
        "src/bom.py",
        "L3",
        guard=guard,
        vault=vault,
        conn=ledger,
        session_id="S-zoom",
        config=config,
        workspace=workspace,
    )
    assert "\ufeff" not in l3
    assert l3.replace("\r\n", "\n") == source
    row = ledger.execute(
        "SELECT * FROM file_ledger WHERE session_id = 'S-zoom'"
    ).fetchone()
    assert row["content_sha256"] == file_ledger.hash_text(raw_text)
    blob = ledger.execute(
        "SELECT content_scrubbed FROM file_blobs "
        "WHERE session_id = 'S-zoom' AND content_sha256 = ?",
        (file_ledger.hash_text(raw_text),),
    ).fetchone()
    assert blob is not None


def test_read_zoom_handles_utf8_bom_javascript_first_line_symbol(
    workspace: Path, ledger: sqlite3.Connection, guard: PathGuard
) -> None:
    target = workspace / "src" / "bom.js"
    source = 'export function ping() {\n  return "pong";\n}\n'
    raw_text = "\ufeff" + source
    target.write_bytes(raw_text.encode("utf-8"))
    vault = make_vault()
    config = make_config()

    l0 = read_zoom(
        "src/bom.js",
        "L0",
        guard=guard,
        vault=vault,
        conn=ledger,
        session_id="S-vis",
        config=config,
        workspace=workspace,
    )
    assert l0.startswith("L0 ")
    assert "ping" in l0
    assert "# L3 fallback" not in l0
    assert "\ufeff" not in l0

    l2 = read_zoom(
        "src/bom.js",
        "L2",
        "ping",
        guard=guard,
        vault=vault,
        conn=ledger,
        session_id="S-vis",
        config=config,
        workspace=workspace,
    )
    assert l2.startswith("L2 ") and "::ping" in l2
    assert 'return "pong"' in l2
    assert "# L3 fallback" not in l2
    assert "\ufeff" not in l2
    row = ledger.execute(
        "SELECT * FROM file_ledger WHERE session_id = 'S-vis'"
    ).fetchone()
    assert row["content_sha256"] == file_ledger.hash_text(raw_text)
