"""Tests for the deterministic repo map L0 (FR-07/FR-08 context)."""

from __future__ import annotations

import copy
import os
import subprocess
from pathlib import Path
from typing import Any

import pytest

from delta_harness.compiler.repo_map import (
    build_repo_map_l0,
    is_watched_ignored,
    repo_map_l0,
)
from delta_harness.compiler.vault import LocalTokenVault
from delta_harness.config import load_config

CONFIG_PATH = Path(__file__).resolve().parent / "fixtures" / "harness.config.json"
GHP = "ghp_" + "A1b2C3d4E5f6G7h8I9j0K1l2M3n4O5p6Q7r8"


def make_config(**overrides: Any) -> dict[str, Any]:
    config = copy.deepcopy(load_config(CONFIG_PATH))
    for key, value in overrides.items():
        if key == "watcher_ignore":
            config["watcher_ignore"] = value
        elif key == "guard":
            config["guard"] = value
        else:
            config[key] = value
    return config


def make_vault() -> LocalTokenVault:
    return LocalTokenVault(
        include_repo_git_shas=False, include_lockfile_hashes=False
    )


def _write_tree(root: Path) -> None:
    (root / "src").mkdir(parents=True)
    (root / "src" / "app.py").write_text(
        '"""App module."""\n\n'
        "def public(value: int) -> int:\n"
        "    return value + 1\n\n"
        "def _hidden():\n"
        "    return 0\n\n"
        "class Service:\n"
        "    def run(self) -> None:\n"
        "        return None\n",
        encoding="utf-8",
    )
    (root / "src" / "widget.js").write_text(
        "export function greet(name) {\n"
        "  return name;\n"
        "}\n\n"
        "export class Widget {\n"
        "  render() {\n"
        "    return 1;\n"
        "  }\n"
        "}\n",
        encoding="utf-8",
    )
    (root / "README.md").write_text(
        "# Project\n\n## Usage\nRun things.\n", encoding="utf-8"
    )
    (root / "data.json").write_text(
        '{"alpha": 1, "beta": {"nested": true}}', encoding="utf-8"
    )
    (root / "notes.txt").write_text("line one\nline two\n", encoding="utf-8")


def test_build_repo_map_l0_outlines_supported_languages(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    _write_tree(ws)
    result = build_repo_map_l0(ws, config=make_config())
    lines = result.splitlines()
    assert lines[0] == "REPO_MAP_L0"
    # Deterministic and sorted by relative path.
    entries = [line for line in lines[1:] if ": " in line]
    paths = [line.split(": ", 1)[0] for line in entries]
    assert paths == sorted(paths)
    assert "README.md" in paths
    assert "data.json" in paths
    assert "notes.txt" in paths
    assert "src/app.py" in paths
    assert "src/widget.js" in paths
    assert result == repo_map_l0(ws, config=make_config())

    app_line = next(line for line in lines if line.startswith("src/app.py: "))
    assert "public" in app_line and "Service" in app_line
    assert "return value + 1" not in app_line

    js_line = next(line for line in lines if line.startswith("src/widget.js: "))
    assert "greet" in js_line and "Widget" in js_line
    assert "return name" not in js_line

    md_line = next(line for line in lines if line.startswith("README.md: "))
    assert "# Project" in md_line and "## Usage" in md_line

    json_line = next(line for line in lines if line.startswith("data.json: "))
    assert "keys:" in json_line and "alpha" in json_line and "beta" in json_line

    notes_line = next(line for line in lines if line.startswith("notes.txt: "))
    assert "(2 lines)" in notes_line


def test_repo_map_skips_ignored_denied_binary_and_symlink_like_entries(
    tmp_path: Path,
) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    (ws / "src").mkdir()
    (ws / "src" / "app.py").write_text("def keep():\n    return 1\n", encoding="utf-8")
    (ws / ".git").mkdir()
    (ws / ".git" / "config").write_text("secret", encoding="utf-8")
    (ws / "__pycache__").mkdir()
    (ws / "__pycache__" / "x.py").write_text("def cached(): pass\n", encoding="utf-8")
    (ws / "debug.log").write_text("log line", encoding="utf-8")
    (ws / ".env").write_text("TOKEN=dummy\n", encoding="utf-8")
    (ws / "keys").mkdir()
    (ws / "keys" / "id.pem").write_text("private", encoding="utf-8")
    (ws / "blob.bin").write_bytes(b"\x00\x01\x02binary")
    (ws / "ignored_custom.dat").write_text("custom ignored", encoding="utf-8")

    config = make_config(
        watcher_ignore=[*make_config()["watcher_ignore"], "**/*.dat"],
    )
    result = build_repo_map_l0(ws, config=config)
    lines = result.splitlines()
    assert any(line.startswith("src/app.py: ") for line in lines)
    joined = "\n".join(lines)
    for forbidden in (
        ".git/config",
        "__pycache__/x.py",
        "debug.log",
        ".env",
        "keys/id.pem",
        "blob.bin",
        "ignored_custom.dat",
    ):
        assert forbidden not in joined
    assert "truncated" in joined  # binary file was omitted and counted


def test_repo_map_truncates_by_max_files_and_max_chars(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    for name in ("a.py", "b.py", "c.py"):
        (ws / name).write_text(f"def {name[0]}():\n    return 1\n", encoding="utf-8")

    limited = build_repo_map_l0(ws, config=make_config(), max_files=2)
    lines = limited.splitlines()
    file_lines = [line for line in lines if ": " in line]
    assert len(file_lines) == 2
    assert lines[-1] == "... truncated 1 file(s)"

    for name in ("a.py", "b.py", "c.py"):
        (ws / name).unlink()
    # First entry fits, later long entries are omitted and the footer still
    # fits within the remaining character budget.
    (ws / "a.py").write_text("def a():\n    return 1\n", encoding="utf-8")
    long_name = "very_long_module_name_that_will_not_fit.py"
    for name in (long_name, "another_" + long_name):
        (ws / name).write_text("def x():\n    return 1\n", encoding="utf-8")
    tiny = build_repo_map_l0(ws, config=make_config(), max_files=10, max_chars=60)
    assert tiny.startswith("REPO_MAP_L0\n")
    assert "truncated 2 file(s)" in tiny
    assert tiny.splitlines()[-1] == "... truncated 2 file(s)"
    assert len([line for line in tiny.splitlines() if ": " in line]) == 1


def test_repo_map_scrubs_secrets_in_signatures_and_skips_missing_or_empty(
    tmp_path: Path,
) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    (ws / "config.py").write_text(
        f'def connect(token="{GHP}") -> None:\n    return None\n',
        encoding="utf-8",
    )
    result = build_repo_map_l0(ws, config=make_config(), vault=make_vault())
    assert GHP not in result
    assert "[SEC_01]" in result
    assert "connect" in result

    empty = tmp_path / "empty"
    empty.mkdir()
    assert build_repo_map_l0(empty, config=make_config()) == ""
    assert build_repo_map_l0(tmp_path / "missing", config=make_config()) == ""


def test_is_watched_ignored_globs() -> None:
    patterns = [
        "**/__pycache__/**",
        "**/.delta_harness/**",
        "**/*.log",
        "src/**/*.py",
    ]
    assert is_watched_ignored("src/__pycache__/a.pyc", patterns)
    assert is_watched_ignored("__pycache__/x.py", patterns)
    assert is_watched_ignored(".delta_harness/ledger.db", patterns)
    assert is_watched_ignored("logs/run.log", patterns)
    assert is_watched_ignored("src/pkg/app.py", patterns)
    assert not is_watched_ignored("src/app.js", patterns)
    assert not is_watched_ignored("README.md", patterns)


def _make_dir_link(target: Path, link: Path) -> bool:
    try:
        os.symlink(target, link, target_is_directory=True)
        return True
    except (OSError, NotImplementedError):
        if os.name == "nt":
            completed = subprocess.run(
                ["cmd", "/c", "mklink", "/J", str(link), str(target)],
                capture_output=True,
                text=True,
                check=False,
            )
            return completed.returncode == 0
        return False


def _remove_link(link: Path) -> None:
    try:
        if link.is_symlink():
            link.unlink()
        elif link.exists():
            os.rmdir(link)
    except OSError:
        pass


def test_repo_map_does_not_follow_symlink_or_junction_outside_workspace(
    tmp_path: Path,
) -> None:
    ws = tmp_path / "ws"
    (ws / "src").mkdir(parents=True)
    (ws / "src" / "app.py").write_text(
        "def keep_visible():\n    return 1\n", encoding="utf-8"
    )
    outside = tmp_path / "outside"
    outside.mkdir()
    leak = outside / "leak.py"
    leak.write_text("def outside_secret():\n    return 2\n", encoding="utf-8")

    cleanup: list[Path] = []
    links: list[str] = []
    file_link = ws / "file_link.py"
    try:
        os.symlink(leak, file_link)
    except (OSError, NotImplementedError):
        pass
    else:
        cleanup.append(file_link)
        links.append("file_link")

    dir_link = ws / "dir_link"
    if _make_dir_link(outside, dir_link):
        cleanup.append(dir_link)
        links.append("dir_link")

    if not links:
        pytest.skip("cannot create symlink or junction on this system")
    if os.name == "nt" and "dir_link" not in links:
        pytest.skip("cannot create Windows directory junction on this system")

    try:
        result = build_repo_map_l0(ws, config=make_config())
        assert any(line.startswith("src/app.py: ") for line in result.splitlines())
        assert "keep_visible" in result
        assert "outside_secret" not in result
        assert "dir_link" not in result
        assert "file_link" not in result
    finally:
        for link in cleanup:
            _remove_link(link)
