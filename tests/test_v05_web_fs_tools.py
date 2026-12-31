"""Tests for v0.5 new tools: websearch/webfetch/glob/list_dir/delete_file."""

from __future__ import annotations

import importlib
import json
import os
import sqlite3
import subprocess
from pathlib import Path
from typing import Any

import httpx
import pytest

from delta_harness.cli import execute_tool_call
from delta_harness.compiler.vault import LocalTokenVault
from delta_harness.config import load_config
from delta_harness.ledger import db, file_ledger
from delta_harness.tools import (
    LOCKED_TOOL_NAMES,
    ToolConfirmationDenied,
    ToolDenied,
    ToolError,
    delete_path,
    glob_files,
    list_dir,
    tool_schemas,
    webfetch,
    websearch,
)
from delta_harness.tools.base import ephemeral_ledger
from delta_harness.tools.path_guard import PathGuard

CONFIG_PATH = Path(__file__).resolve().parent / "fixtures" / "harness.config.json"
GHP = "ghp_" + "A1b2C3d4E5f6G7h8I9j0K1l2M3n4O5p6Q7r8"


def make_config() -> dict[str, Any]:
    return load_config(CONFIG_PATH)


def make_vault() -> LocalTokenVault:
    return LocalTokenVault(
        include_repo_git_shas=False, include_lockfile_hashes=False
    )


def always_yes(_prompt: str) -> bool:
    return True


def always_no(_prompt: str) -> bool:
    return False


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


def test_new_tool_schemas_are_locked_with_safe_parameters() -> None:
    names = tuple(item["function"]["name"] for item in tool_schemas())
    assert names == LOCKED_TOOL_NAMES
    assert names[-5:] == (
        "websearch",
        "webfetch",
        "glob",
        "list_dir",
        "delete_file",
    )
    for schema in tool_schemas():
        fn = schema["function"]
        assert fn["description"]
        assert fn["parameters"]["type"] == "object"
        assert len(fn["parameters"]["required"]) <= 3
        assert fn["parameters"]["additionalProperties"] is False
    by_name = {
        item["function"]["name"]: item["function"] for item in tool_schemas()
    }
    assert by_name["websearch"]["parameters"]["required"] == ["query"]
    assert by_name["webfetch"]["parameters"]["required"] == ["url"]
    assert by_name["glob"]["parameters"]["required"] == ["pattern"]
    assert by_name["list_dir"]["parameters"]["required"] == ["path"]
    assert by_name["delete_file"]["parameters"]["required"] == ["path"]


def test_glob_and_list_dir_respect_guard_ignore_and_workspace_bounds(
    tmp_path: Path,
) -> None:
    workspace = tmp_path / "ws"
    (workspace / "src").mkdir(parents=True)
    (workspace / "src" / "app.py").write_text("print('a')\n", encoding="utf-8")
    (workspace / "src" / "util.py").write_text("print('b')\n", encoding="utf-8")
    (workspace / "README.md").write_text("# readme\n", encoding="utf-8")
    (workspace / ".env").write_text("SECRET=raw\n", encoding="utf-8")
    (workspace / ".git").mkdir()
    (workspace / ".git" / "config").write_text("[core]\n", encoding="utf-8")
    (workspace / "node_modules" / "pkg").mkdir(parents=True)
    (workspace / "node_modules" / "pkg" / "index.js").write_text(
        "module.exports = 1\n", encoding="utf-8"
    )
    outside = tmp_path / "outside.txt"
    outside.write_text("outside\n", encoding="utf-8")

    cfg = make_config()
    guard = PathGuard(workspace, config=cfg)
    vault = make_vault()

    matches = glob_files(
        "**/*.py",
        guard=guard,
        vault=vault,
        config=cfg,
        workspace=workspace,
    )
    assert matches.splitlines() == ["src/app.py", "src/util.py"]
    assert glob_files(
        "**/*",
        max_results=1,
        guard=guard,
        vault=vault,
        config=cfg,
        workspace=workspace,
    ) == "README.md\n... truncated at 1 matches"

    listed = list_dir(
        ".",
        guard=guard,
        vault=vault,
        config=cfg,
        workspace=workspace,
    )
    lines = listed.splitlines()
    assert "src/" in lines
    assert "README.md" in lines
    assert not any(".env" in line for line in lines)
    assert not any("node_modules" in line for line in lines)
    assert not any(".git" in line for line in lines)

    recursive = list_dir(
        ".",
        recursive=True,
        guard=guard,
        vault=vault,
        config=cfg,
        workspace=workspace,
    )
    assert "src/" in recursive
    assert "src/app.py" in recursive
    assert "README.md" in recursive
    assert ".env" not in recursive

    sub = list_dir(
        "src",
        guard=guard,
        vault=vault,
        config=cfg,
        workspace=workspace,
    )
    assert sub.splitlines() == ["src/app.py", "src/util.py"]

    with pytest.raises(ToolError) as excinfo:
        list_dir(
            "README.md",
            guard=guard,
            vault=vault,
            config=cfg,
            workspace=workspace,
        )
    assert excinfo.value.code == "not_a_directory"

    for path_arg in ("../outside.txt", str(outside), "../"):
        with pytest.raises(ToolDenied) as excinfo:
            list_dir(
                path_arg,
                guard=guard,
                vault=vault,
                config=cfg,
                workspace=workspace,
            )
        assert excinfo.value.code == "path_denied"
        with pytest.raises(ToolDenied) as excinfo:
            glob_files(
                "**/*",
                path_arg,
                guard=guard,
                vault=vault,
                config=cfg,
                workspace=workspace,
            )
        assert excinfo.value.code == "path_denied"

    with pytest.raises(ToolError) as excinfo:
        glob_files(
            "/etc/*",
            guard=guard,
            vault=vault,
            config=cfg,
            workspace=workspace,
        )
    assert excinfo.value.code == "invalid_arguments"


def test_glob_and_list_dir_skip_symlink_and_junction_targets(
    tmp_path: Path,
) -> None:
    workspace = tmp_path / "ws"
    workspace.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "secret.py").write_text("OUTSIDE = True\n", encoding="utf-8")
    links: list[Path] = []
    dirlink = workspace / "linked_outside"
    if _make_dir_link(outside, dirlink):
        links.append(dirlink)
    try:
        file_link = workspace / "linked_file.py"
        try:
            os.symlink(outside / "secret.py", file_link)
            links.append(file_link)
        except (OSError, NotImplementedError):
            pass
        if not links:
            pytest.skip("cannot create symlink or junction on this system")
        cfg = make_config()
        guard = PathGuard(workspace, config=cfg)
        vault = make_vault()
        assert glob_files(
            "**/*.py",
            guard=guard,
            vault=vault,
            config=cfg,
            workspace=workspace,
        ) == ""
        listed = list_dir(
            ".",
            recursive=True,
            guard=guard,
            vault=vault,
            config=cfg,
            workspace=workspace,
        )
        assert "secret.py" not in listed
        assert "linked_outside" not in listed
        assert "linked_file.py" not in listed
        with pytest.raises(ToolDenied) as excinfo:
            list_dir(
                "linked_outside",
                guard=guard,
                vault=vault,
                config=cfg,
                workspace=workspace,
            )
        assert excinfo.value.code == "path_denied"
    finally:
        for link in links:
            _remove_link(link)


def test_delete_file_confirmation_guard_tree_and_ledger_cleanup(
    tmp_path: Path,
) -> None:
    workspace = tmp_path / "ws"
    workspace.mkdir()
    victim = workspace / "a.txt"
    victim.write_text("delete me\n", encoding="utf-8")
    protected = workspace / "AGENTS.md"
    protected.write_text("# rules\n", encoding="utf-8")
    never = workspace / "harness.config.json"
    never.write_text("{}", encoding="utf-8")
    tree = workspace / "tree"
    (tree / "nested").mkdir(parents=True)
    (tree / "nested" / "b.txt").write_text("b\n", encoding="utf-8")
    outside = tmp_path / "outside.txt"
    outside.write_text("outside\n", encoding="utf-8")

    cfg = make_config()
    guard = PathGuard(workspace, config=cfg)
    vault = make_vault()

    # Track the file in the ledger, then verify delete removes the registry row.
    conn = ephemeral_ledger("S-delete")
    try:
        scrubbed = vault.scrub(victim.read_text(encoding="utf-8"), origin_path=victim)
        file_ledger.register_or_check(
            conn,
            "S-delete",
            victim,
            1,
            1,
            scrubbed,
            file_ledger.hash_text(victim.read_text(encoding="utf-8")),
            lane="executor",
            epoch_number=1,
            vault=vault,
            config=cfg,
        )
        prompts: list[str] = []
        result = delete_path(
            "a.txt",
            guard=guard,
            vault=vault,
            config=cfg,
            workspace=workspace,
            conn=conn,
            session_id="S-delete",
            confirm_fn=lambda prompt: prompts.append(prompt) or True,
        )
        assert result == "deleted file a.txt"
        assert not victim.exists()
        assert len(prompts) == 1
        assert "Delete file requires manual confirmation" in prompts[0]
        assert "a.txt" in prompts[0]
        remaining = conn.execute(
            "SELECT COUNT(*) FROM file_registry WHERE session_id = ?",
            ("S-delete",),
        ).fetchone()[0]
        assert remaining == 0
        ledger_rows = conn.execute(
            "SELECT COUNT(*) FROM file_ledger WHERE session_id = ?",
            ("S-delete",),
        ).fetchone()[0]
        assert ledger_rows == 0
    finally:
        conn.close()

    # Protected path requires explicit confirmation and preserves on denial.
    with pytest.raises(ToolConfirmationDenied):
        delete_path(
            "AGENTS.md",
            guard=guard,
            vault=vault,
            config=cfg,
            workspace=workspace,
            confirm_fn=always_no,
        )
    assert protected.exists()
    protected_prompt = delete_path(
        "AGENTS.md",
        guard=guard,
        vault=vault,
        config=cfg,
        workspace=workspace,
        confirm_fn=lambda prompt: "Protected path" in prompt,
    )
    assert "deleted file" in protected_prompt
    assert not protected.exists()

    # never-write config denied even with confirmation.
    with pytest.raises(ToolDenied) as excinfo:
        delete_path(
            "harness.config.json",
            guard=guard,
            vault=vault,
            config=cfg,
            workspace=workspace,
            confirm_fn=always_yes,
        )
    assert excinfo.value.code == "path_denied"
    assert never.exists()

    # Outside/traversal and workspace root are denied.
    for bad_path in ("../outside.txt", str(outside), "."):
        with pytest.raises(ToolError) as excinfo:
            delete_path(
                bad_path,
                guard=guard,
                vault=vault,
                config=cfg,
                workspace=workspace,
                confirm_fn=always_yes,
            )
        assert excinfo.value.code in {"path_denied", "invalid_arguments"}
    assert outside.exists()
    assert workspace.exists()

    # Non-empty directory requires recursive=true and confirmation.
    with pytest.raises(ToolError) as excinfo:
        delete_path(
            "tree",
            guard=guard,
            vault=vault,
            config=cfg,
            workspace=workspace,
            confirm_fn=always_yes,
        )
    assert excinfo.value.code == "directory_not_empty"
    assert tree.exists()
    with pytest.raises(ToolConfirmationDenied):
        delete_path(
            "tree",
            recursive=True,
            guard=guard,
            vault=vault,
            config=cfg,
            workspace=workspace,
            confirm_fn=always_no,
        )
    assert tree.exists()
    prompts = []
    result = delete_path(
        "tree",
        recursive=True,
        guard=guard,
        vault=vault,
        config=cfg,
        workspace=workspace,
        confirm_fn=lambda prompt: prompts.append(prompt) or True,
    )
    assert "deleted directory tree (1 files, 2 directories)" in result
    assert not tree.exists()
    assert prompts and "Delete directory requires manual confirmation" in prompts[0]


def test_delete_file_requires_confirmation_even_for_single_file_and_default_denies(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    workspace = tmp_path / "ws"
    workspace.mkdir()
    victim = workspace / "solo.txt"
    victim.write_text("keep\n", encoding="utf-8")
    cfg = make_config()
    guard = PathGuard(workspace, config=cfg)
    vault = make_vault()

    monkeypatch.setattr("builtins.input", lambda prompt="": "")
    with pytest.raises(ToolConfirmationDenied):
        delete_path(
            "solo.txt",
            guard=guard,
            vault=vault,
            config=cfg,
            workspace=workspace,
        )
    assert victim.exists()

    with pytest.raises(ToolConfirmationDenied):
        delete_path(
            "solo.txt",
            guard=guard,
            vault=vault,
            config=cfg,
            workspace=workspace,
            confirm_fn=always_no,
        )
    assert victim.exists()

    prompts: list[str] = []
    result = delete_path(
        "solo.txt",
        guard=guard,
        vault=vault,
        config=cfg,
        workspace=workspace,
        confirm_fn=lambda prompt: prompts.append(prompt) or True,
    )
    assert result == "deleted file solo.txt"
    assert not victim.exists()
    assert len(prompts) == 1
    assert "Delete file requires manual confirmation" in prompts[0]
    assert "solo.txt" in prompts[0]


def test_delete_file_rejects_dot_git_and_parents_even_with_confirmation(
    tmp_path: Path,
) -> None:
    workspace = tmp_path / "ws"
    workspace.mkdir()
    git_dir = workspace / ".git"
    (git_dir / "objects").mkdir(parents=True)
    (git_dir / "config").write_text("[core]\n", encoding="utf-8")
    (git_dir / "objects" / "obj").write_text("x\n", encoding="utf-8")
    project = workspace / "project"
    (project / ".git").mkdir(parents=True)
    (project / ".git" / "HEAD").write_text("ref\n", encoding="utf-8")
    (project / "src").mkdir()
    (project / "src" / "app.py").write_text("print(1)\n", encoding="utf-8")
    outer = workspace / "outer"
    (outer / "sub" / ".git").mkdir(parents=True)
    (outer / "sub" / ".git" / "HEAD").write_text("x\n", encoding="utf-8")
    (outer / "keep.txt").write_text("keep\n", encoding="utf-8")

    cfg = make_config()
    cfg.setdefault("guard", {})["deny_paths"] = []
    guard = PathGuard(workspace, config=cfg)
    vault = make_vault()
    prompts: list[str] = []

    for target, recursive in (
        (".git/config", False),
        (".git", True),
        ("project", True),
        ("outer", True),
    ):
        with pytest.raises(ToolDenied) as excinfo:
            delete_path(
                target,
                recursive=recursive,
                guard=guard,
                vault=vault,
                config=cfg,
                workspace=workspace,
                confirm_fn=lambda prompt: prompts.append(prompt) or True,
            )
        assert excinfo.value.code == "path_denied"
        assert ".git" in str(excinfo.value).lower()

    assert prompts == []
    assert (git_dir / "config").exists()
    assert (git_dir / "objects" / "obj").exists()
    assert (project / ".git" / "HEAD").exists()
    assert (project / "src" / "app.py").exists()
    assert (outer / "sub" / ".git" / "HEAD").exists()
    assert (outer / "keep.txt").exists()


def test_delete_file_refuses_symlink_and_junction_targets(tmp_path: Path) -> None:
    workspace = tmp_path / "ws"
    workspace.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    victim = outside / "victim.txt"
    victim.write_text("keep\n", encoding="utf-8")
    links: list[Path] = []
    try:
        file_link = workspace / "link.txt"
        try:
            os.symlink(victim, file_link)
            links.append(file_link)
        except (OSError, NotImplementedError):
            pass
        dirlink = workspace / "dirlink"
        if _make_dir_link(outside, dirlink):
            links.append(dirlink)
        if not links:
            pytest.skip("cannot create symlink or junction on this system")
        cfg = make_config()
        guard = PathGuard(workspace, config=cfg)
        for link in links:
            with pytest.raises(ToolDenied) as excinfo:
                delete_path(
                    link.name,
                    recursive=True,
                    guard=guard,
                    vault=make_vault(),
                    config=cfg,
                    workspace=workspace,
                    confirm_fn=always_yes,
                )
            assert excinfo.value.code == "path_denied"
        assert victim.exists()
        assert outside.exists()
    finally:
        for link in links:
            _remove_link(link)


def test_execute_tool_call_dispatches_new_tools_and_scope_guards(
    tmp_path: Path,
) -> None:
    workspace = tmp_path / "ws"
    workspace.mkdir()
    (workspace / "a.py").write_text("print(1)\n", encoding="utf-8")
    (workspace / "b.txt").write_text("bye\n", encoding="utf-8")
    cfg = make_config()
    guard = PathGuard(workspace, config=cfg)
    vault = make_vault()
    conn = ephemeral_ledger("S-new-tools")
    try:
        common = dict(
            path_guard=guard,
            vault=vault,
            conn=conn,
            session_id="S-new-tools",
            config=cfg,
            workspace=workspace,
            confirm_fn=always_yes,
        )
        assert execute_tool_call(
            "glob", {"pattern": "**/*.py"}, **common
        ).splitlines() == ["a.py"]
        assert "a.py" in execute_tool_call(
            "list_dir", {"path": "."}, **common
        )
        # Alias maps to canonical tool name.
        assert "deleted file b.txt" in execute_tool_call(
            "delete", {"path": "b.txt"}, **common
        )
        assert not (workspace / "b.txt").exists()

        with pytest.raises(ToolError) as excinfo:
            execute_tool_call(
                "glob", {"pattern": "**/*.py"}, **{**common, "mode": "multi-agent"}
            )
        assert excinfo.value.code == "mode_forbidden"
        with pytest.raises(ToolError) as excinfo:
            execute_tool_call(
                "glob", {"pattern": "**/*.py"}, **{**common, "lane": "planner"}
            )
        assert excinfo.value.code == "planner_read_only"
        denied_cfg = json.loads(json.dumps(cfg))
        denied_cfg.setdefault("runtime", {})["denied_tools"] = ["delete_file"]
        with pytest.raises(ToolError) as excinfo:
            execute_tool_call(
                "delete", {"path": "a.py"}, **{**common, "config": denied_cfg}
            )
        assert excinfo.value.code == "tool_denied"
    finally:
        conn.close()


def test_webfetch_extracts_text_scrubs_and_blocks_ssrf_and_redirects() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        assert str(request.url) == "https://example.com/page"
        return httpx.Response(
            200,
            headers={"content-type": "text/html; charset=utf-8"},
            text=(
                "<html><head><script>alert('bad')</script></head>"
                f"<body><h1>Judul</h1><p>Halo {GHP}</p></body></html>"
            ),
        )

    vault = make_vault()
    result = webfetch(
        "https://example.com/page",
        transport=httpx.MockTransport(handler),
        vault=vault,
        confirm_fn=always_yes,
        config=make_config(),
    )
    assert "URL: https://example.com/page" in result
    assert "Status: 200" in result
    assert "Judul" in result
    assert "Halo" in result
    assert "alert('bad')" not in result
    assert GHP not in result
    assert "[SEC_" in result

    calls: list[str] = []

    def never_called(request: httpx.Request) -> httpx.Response:  # pragma: no cover
        calls.append(str(request.url))
        return httpx.Response(200, text="no")

    with pytest.raises(ToolConfirmationDenied):
        webfetch(
            "https://example.com/page",
            transport=httpx.MockTransport(never_called),
            confirm_fn=always_no,
            vault=vault,
        )
    assert calls == []

    for bad_url in (
        "http://127.0.0.1/",
        "http://localhost/",
        "http://[::1]/",
        "http://169.254.169.254/latest/meta-data",
        "http://user:pass@example.com/",
        "file:///etc/passwd",
        "ftp://example.com/file",
    ):
        with pytest.raises(ToolError):
            webfetch(
                bad_url,
                transport=httpx.MockTransport(never_called),
                confirm_fn=always_yes,
                vault=vault,
            )

    # DNS resolver returning a private address is rejected without HTTP.
    with pytest.raises(ToolError) as excinfo:
        webfetch(
            "https://evil.example/page",
            resolver=lambda host, port: ["127.0.0.1"],
            confirm_fn=always_yes,
            vault=vault,
        )
    assert excinfo.value.code == "url_not_allowed"

    redirect_calls: list[str] = []

    def redirect_to_private(request: httpx.Request) -> httpx.Response:
        redirect_calls.append(str(request.url))
        return httpx.Response(
            302,
            headers={"location": "http://127.0.0.1/secret"},
        )

    with pytest.raises(ToolError) as excinfo:
        webfetch(
            "https://example.com/start",
            transport=httpx.MockTransport(redirect_to_private),
            confirm_fn=always_yes,
            vault=vault,
        )
    assert excinfo.value.code == "url_not_allowed"
    assert len(redirect_calls) == 1

    def binary(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            headers={"content-type": "image/png"},
            content=b"\x89PNG\r\n",
        )

    with pytest.raises(ToolError) as excinfo:
        webfetch(
            "https://example.com/image.png",
            transport=httpx.MockTransport(binary),
            confirm_fn=always_yes,
            vault=vault,
        )
    assert excinfo.value.code == "unsupported_content_type"


def test_webfetch_bounds_response_and_uses_receipt_for_large_output() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            headers={"content-type": "text/plain"},
            text="line\n" * 5000,
        )

    result = webfetch(
        "https://example.com/big",
        max_bytes=1024,
        transport=httpx.MockTransport(handler),
        vault=make_vault(),
        confirm_fn=always_yes,
        config=make_config(),
    )
    assert result.startswith("[RCPT-01] webfetch: https://example.com/big")

    def small_overflow(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            headers={"content-type": "text/plain"},
            text="x\n" * 20_000,
        )

    receipt_result = webfetch(
        "https://example.com/huge",
        transport=httpx.MockTransport(small_overflow),
        vault=make_vault(),
        confirm_fn=always_yes,
        config=make_config(),
    )
    assert receipt_result.startswith("[RCPT-01] webfetch: https://example.com/huge")


def test_websearch_parses_scrubs_and_requires_confirmation() -> None:
    seen_queries: list[str] = []
    html = f"""
    <html><body>
      <a rel="nofollow" class="result__a"
         href="//duckduckgo.com/l/?uddg=https%3A%2F%2Fexample.com%2Fa">
         Result <b>A</b>
      </a>
      <a class="result__snippet">Snippet A with {GHP}</a>
      <a class="result__a" href="https://example.com/b">Result B</a>
      <div class="result__snippet">Snippet B</div>
    </body></html>
    """

    def handler(request: httpx.Request) -> httpx.Response:
        seen_queries.append(str(request.url.params.get("q")))
        return httpx.Response(
            200, headers={"content-type": "text/html"}, text=html
        )

    vault = make_vault()
    result = websearch(
        f"find {GHP}",
        transport=httpx.MockTransport(handler),
        vault=vault,
        confirm_fn=always_yes,
        config=make_config(),
    )
    assert seen_queries == ["find [SEC_01]"]
    assert GHP not in result
    assert "[SEC_" in result
    assert "1. Result A" in result
    assert "https://example.com/a" in result
    assert "Snippet A" in result
    assert "2. Result B" in result
    assert "https://example.com/b" in result

    limited = websearch(
        "query",
        max_results=1,
        transport=httpx.MockTransport(handler),
        vault=vault,
        confirm_fn=always_yes,
        config=make_config(),
    )
    assert "Result B" not in limited

    with pytest.raises(ToolConfirmationDenied):
        websearch(
            "secret query",
            transport=httpx.MockTransport(handler),
            vault=vault,
            confirm_fn=always_no,
        )
    assert len(seen_queries) == 2

    def empty(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, text="<html></html>")

    assert (
        websearch(
            "none",
            transport=httpx.MockTransport(empty),
            vault=vault,
            confirm_fn=always_yes,
        )
        == "No results found."
    )

    def failing(request: httpx.Request) -> httpx.Response:
        return httpx.Response(503, text="down")

    with pytest.raises(ToolError) as excinfo:
        websearch(
            "fail",
            transport=httpx.MockTransport(failing),
            vault=vault,
            confirm_fn=always_yes,
        )
    assert excinfo.value.code == "http_error"


def test_web_tools_require_confirmation_before_dns_or_http(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    events: list[str] = []

    def resolver(host: str, port: int) -> list[str]:
        events.append(f"dns:{host}:{port}")
        return ["93.184.216.34"]

    def handler(request: httpx.Request) -> httpx.Response:
        events.append(f"http:{request.url}")
        return httpx.Response(
            200, headers={"content-type": "text/plain"}, text="ok"
        )

    transport = httpx.MockTransport(handler)
    vault = make_vault()

    def deny(prompt: str) -> bool:
        events.append(f"confirm:{prompt.splitlines()[0]}")
        return False

    with pytest.raises(ToolConfirmationDenied):
        webfetch(
            "https://example.com/page",
            resolver=resolver,
            transport=transport,
            vault=vault,
            confirm_fn=deny,
        )
    assert events == ["confirm:Web fetch requires manual confirmation (no network sandbox/allowlist):"]

    events.clear()
    with pytest.raises(ToolConfirmationDenied):
        websearch(
            "query",
            endpoint="https://search.example/html",
            resolver=resolver,
            transport=transport,
            vault=vault,
            confirm_fn=deny,
        )
    assert events == ["confirm:Web search requires manual confirmation (no network sandbox/allowlist):"]

    # Default confirmation (no confirm_fn) denies on empty stdin before any DNS.
    def default_deny(prompt: str = "") -> str:
        events.append("default-confirm")
        return ""

    monkeypatch.setattr("builtins.input", default_deny)
    events.clear()
    with pytest.raises(ToolConfirmationDenied):
        webfetch(
            "https://example.com/default",
            resolver=resolver,
            transport=transport,
            vault=vault,
        )
    assert events == ["default-confirm"]
    events.clear()
    with pytest.raises(ToolConfirmationDenied):
        websearch(
            "default query",
            endpoint="https://search.example/default",
            resolver=resolver,
            transport=transport,
            vault=vault,
        )
    assert events == ["default-confirm"]

    # After approval, DNS validation runs before the HTTP request.
    events.clear()

    def approve(prompt: str) -> bool:
        events.append("confirm")
        return True

    result = webfetch(
        "https://example.com/ok",
        resolver=resolver,
        transport=transport,
        vault=vault,
        confirm_fn=approve,
    )
    assert "ok" in result
    assert events[0] == "confirm"
    assert events[1].startswith("dns:example.com:")
    assert events[-1] == "http:https://example.com/ok"


def test_websearch_execute_dispatch_with_mocked_http(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    web_module = importlib.import_module("delta_harness.tools.web")
    cfg = make_config()
    cfg["tools"] = {"websearch": {"endpoint": "https://search.example/html"}}
    workspace = tmp_path / "ws"
    workspace.mkdir()
    guard = PathGuard(workspace, config=cfg)
    vault = make_vault()
    conn = ephemeral_ledger("S-web")

    def fake_resolver(host: str, port: int) -> list[str]:
        return ["93.184.216.34"]

    monkeypatch.setattr(web_module, "_default_resolver", fake_resolver)

    class _FakeStream:
        def __init__(self, response: httpx.Response) -> None:
            self._response = response

        def __enter__(self) -> httpx.Response:
            return self._response

        def __exit__(self, *args: Any) -> None:
            return None

    class _FakeClient:
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            pass

        def __enter__(self) -> "_FakeClient":
            return self

        def __exit__(self, *args: Any) -> None:
            return None

        def stream(
            self, method: str, url: str, **kwargs: Any
        ) -> _FakeStream:
            assert method == "GET"
            assert url == "https://search.example/html"
            assert kwargs.get("params") == {"q": "hello"}
            response = httpx.Response(
                200,
                headers={"content-type": "text/html; charset=utf-8"},
                text=(
                    '<a class="result__a" href="https://example.com/x">X</a>'
                    '<div class="result__snippet">Y</div>'
                ),
            )
            return _FakeStream(response)

    monkeypatch.setattr(web_module.httpx, "Client", _FakeClient)
    try:
        result = execute_tool_call(
            "websearch",
            {"query": "hello"},
            path_guard=guard,
            vault=vault,
            conn=conn,
            session_id="S-web",
            config=cfg,
            workspace=workspace,
            confirm_fn=always_yes,
        )
        assert "1. X" in result
        assert "https://example.com/x" in result

        # Planner is read-only and does not receive the web tools.
        with pytest.raises(ToolError) as excinfo:
            execute_tool_call(
                "websearch",
                {"query": "hello"},
                path_guard=guard,
                vault=vault,
                conn=conn,
                session_id="S-web",
                config=cfg,
                workspace=workspace,
                confirm_fn=always_yes,
                lane="planner",
            )
        assert excinfo.value.code == "planner_read_only"
    finally:
        conn.close()
