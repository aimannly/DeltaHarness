"""Regression tests for SEC-19..SEC-33 (web, CLI vaults, session tools)."""

from __future__ import annotations

import asyncio
import hashlib
import io
import json
import os
import subprocess
import sys
import uuid
from datetime import date
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import httpx
import pytest
from rich.console import Console
from typer.testing import CliRunner

from delta_harness.cli import HarnessSession, app, execute_tool_call
from delta_harness.compiler.vault import LocalTokenVault, ScrubbedText
from delta_harness.config import load_config
from delta_harness.ledger import db
from delta_harness.router import NineRouterClient, UsageMetrics
from delta_harness.tools import (
    PathGuard,
    ToolDenied,
    ToolError,
    delete_path,
    open_verified,
    read_file,
    webfetch,
    websearch,
    write_file,
)

CONFIG_PATH = Path(__file__).resolve().parent / "fixtures" / "harness.config.json"


@pytest.fixture(autouse=True)
def _isolate_harness_home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    home = tmp_path / "harness_home"
    home.mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("DELTA_HARNESS_HOME", str(home))
    monkeypatch.delenv("NINE_ROUTER_API_KEY", raising=False)
    yield


def _make_config() -> dict[str, Any]:
    return json.loads(json.dumps(load_config(CONFIG_PATH)))


def _make_vault() -> LocalTokenVault:
    return LocalTokenVault(
        include_repo_git_shas=False, include_lockfile_hashes=False
    )


def _always_yes(_prompt: str) -> bool:
    return True


def _make_junction(target: Path, link: Path) -> bool:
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


def _make_file_symlink(target: Path, link: Path) -> bool:
    try:
        os.symlink(target, link)
        return True
    except (OSError, NotImplementedError):
        return False


def _remove_link(link: Path) -> None:
    try:
        if link.is_symlink():
            link.unlink()
        elif os.path.lexists(link):
            os.rmdir(link)
    except OSError:
        pass


class _FakeLLM:
    def __init__(self, responses: list[Any] | None = None, *, content: str = "ok"):
        self._responses = list(responses or [])
        self.default_content = content
        self.calls: list[dict[str, Any]] = []

    async def chat(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        if self._responses:
            return self._responses.pop(0)
        return SimpleNamespace(
            content=self.default_content,
            tool_calls=None,
            usage=UsageMetrics(
                input_tokens=100,
                cached_tokens=0,
                output_tokens=10,
                usage_status="exact",
                t_miss=100,
            ),
        )

    async def aclose(self) -> None:
        return None


def _result(
    content: str = "",
    *,
    tool_calls: list[dict[str, Any]] | None = None,
) -> SimpleNamespace:
    return SimpleNamespace(
        content=content,
        tool_calls=tool_calls,
        usage=UsageMetrics(
            input_tokens=100,
            cached_tokens=0,
            output_tokens=10,
            usage_status="exact",
            t_miss=100,
        ),
    )


def _tool_call(call_id: str, name: str, arguments: Any) -> dict[str, Any]:
    arguments_text = (
        arguments
        if isinstance(arguments, str)
        else json.dumps(arguments, ensure_ascii=False)
    )
    return {
        "id": call_id,
        "type": "function",
        "function": {"name": name, "arguments": arguments_text},
    }


def _make_session(
    tmp_path: Path,
    client: Any,
    *,
    workspace: Path | None = None,
    config: dict[str, Any] | None = None,
    config_path: Path = CONFIG_PATH,
    session_id: str = "S-hard",
    **kwargs: Any,
) -> tuple[HarnessSession, Path, io.StringIO]:
    ws = workspace if workspace is not None else tmp_path / "ws"
    ws.mkdir(parents=True, exist_ok=True)
    stream = io.StringIO()
    console = Console(
        file=stream, width=220, force_terminal=False, color_system=None
    )
    session = HarnessSession(
        config=config if config is not None else _make_config(),
        config_path=config_path,
        workspace=ws,
        client=client,
        console=console,
        interactive=kwargs.pop("interactive", False),
        confirm_fn=kwargs.pop("confirm_fn", lambda _p: False),
        session_id=session_id,
        ledger_path=kwargs.pop("ledger_path", tmp_path / "ledger.db"),
        usage_db_path=kwargs.pop("usage_db_path", tmp_path / "global_usage.db"),
        project_hash=kwargs.pop("project_hash", "test-project"),
        **kwargs,
    )
    return session, ws, stream


def _make_cli_config(tmp_path: Path) -> tuple[Path, Path, dict[str, Any]]:
    ws = tmp_path / "ws"
    ws.mkdir()
    cfg = _make_config()
    cfg["runtime"]["global_usage_db"] = str(tmp_path / "usage.db")
    cfg["vault"]["custom_patterns_file"] = ".delta_harness/vault_patterns.toml"
    pattern_dir = ws / ".delta_harness"
    pattern_dir.mkdir(parents=True, exist_ok=True)
    (pattern_dir / "vault_patterns.toml").write_text(
        '[[patterns]]\nname = "internal"\nregex = "INT-[A-Z0-9]{4}"\n',
        encoding="utf-8",
    )
    cfg_path = ws / "harness.config.json"
    cfg_path.write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    return ws, cfg_path, cfg


def test_sec19_status_export_usage_scrub_with_custom_patterns_and_env(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ws, cfg_path, cfg = _make_cli_config(tmp_path)
    cfg["gateway"]["base_url"] = "http://INT-AB12.example:20128/v1"
    cfg["models"]["executor"]["id"] = "custom/INT-AB12"
    cfg_path.write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    monkeypatch.setenv("CUSTOM_DEMO_TOKEN", "dummylowentropy")
    runner = CliRunner()

    status = runner.invoke(app, ["status", "--config", str(cfg_path)])
    assert status.exit_code == 0, status.output
    assert "INT-AB12" not in status.output
    assert "dummylowentropy" not in status.output
    assert "[SEC_" in status.output

    ledger_path = ws / ".delta_harness" / "ledger.db"
    db.init_ledger_db(ledger_path)
    conn = db.connect(ledger_path)
    try:
        db.insert_session(conn, session_id="S-cli", pinned_prefix_hash="h")
        db.insert_execution_transcript(
            conn,
            session_id="S-cli",
            epoch_number=1,
            turn_index=1,
            role="assistant",
            content_scrubbed=ScrubbedText._trusted("clean placeholder content"),
        )
        db.insert_file_registry(
            conn,
            session_id="S-cli",
            file_id="f01",
            canonical_path=ScrubbedText._trusted("notes.txt"),
        )
        digest = hashlib.sha256(b"hello INT-AB12 dummylowentropy").hexdigest()
        db.insert_file_blob(
            conn,
            session_id="S-cli",
            content_sha256=digest,
            content_scrubbed=ScrubbedText._trusted("blob"),
        )
        db.insert_file_ledger(
            conn,
            session_id="S-cli",
            file_id="f01",
            content_sha256=digest,
            zoom_level="L0",
            visible_line_ranges="",
        )
        conn.execute(
            "UPDATE execution_transcript SET content_scrubbed = ? "
            "WHERE session_id = 'S-cli'",
            ("raw INT-AB12 dummylowentropy",),
        )
        conn.commit()
    finally:
        conn.close()

    exported = runner.invoke(
        app,
        [
            "export",
            "--config",
            str(cfg_path),
            "--ledger",
            str(ledger_path),
            "--session",
            "S-cli",
        ],
    )
    assert exported.exit_code == 0, exported.output
    assert "INT-AB12" not in exported.output
    assert "dummylowentropy" not in exported.output
    assert "[SEC_" in exported.output
    payload = json.loads(exported.output)
    assert payload["files"][0]["content_sha256"] == digest

    usage_db = tmp_path / "usage.db"
    db.init_global_usage_db(usage_db)
    uconn = db.connect(usage_db)
    try:
        db.insert_usage_event(
            uconn,
            request_id="req-cli",
            project_hash="proj",
            session_id="S-u",
            execution_mode="coding",
            agent_tier="executor",
            provider="INT-AB12",
            model_id="dummylowentropy",
            recorded_date=date.today().isoformat(),
        )
        uconn.commit()
    finally:
        uconn.close()
    usage = runner.invoke(
        app,
        [
            "usage",
            "--config",
            str(cfg_path),
            "--usage-db",
            str(usage_db),
            "--days",
            "7",
            "--today",
            date.today().isoformat(),
        ],
    )
    assert usage.exit_code == 0, usage.output
    assert "INT-AB12" not in usage.output
    assert "dummylowentropy" not in usage.output
    assert "[SEC_" in usage.output


def test_sec38_live_custom_pattern_reload_scrubs_new_matches(
    tmp_path: Path,
) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    pattern_dir = ws / ".delta_harness"
    pattern_dir.mkdir()
    pattern_file = pattern_dir / "vault_patterns.toml"
    pattern_file.write_text(
        '[[patterns]]\nname = "old"\nregex = "OLD-[0-9]{4}"\n',
        encoding="utf-8",
    )
    cfg = _make_config()
    cfg["vault"]["custom_patterns_file"] = ".delta_harness/vault_patterns.toml"
    cfg_path = ws / "harness.config.json"
    cfg_path.write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    fake = _FakeLLM(content="ok")
    session, _, _ = _make_session(
        tmp_path,
        fake,
        workspace=ws,
        config=cfg,
        session_id="S-reload",
        ledger_path=tmp_path / "ledger.db",
        config_path=cfg_path,
    )
    try:
        assert "[SEC_" not in session.vault.scrub("NEW-1234").text
        pattern_file.write_text(
            '[[patterns]]\nname = "new"\nregex = "NEW-[0-9]{4}"\n',
            encoding="utf-8",
        )
        session._reload_runtime_config()
        scrubbed = session.vault.scrub("NEW-1234").text
        assert "NEW-1234" not in scrubbed
        assert "[SEC_" in scrubbed
    finally:
        session.close()


def test_sec37_tui_state_vault_loads_config_secrets_and_custom_patterns(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from delta_harness.tui import app as tui_app

    if getattr(tui_app, "CockpitApp", None) is None:
        pytest.skip("Textual TUI extra is not installed")
    ws, cfg_path, _cfg = _make_cli_config(tmp_path)
    monkeypatch.setenv("TUI_DEMO_KEY", "plainlowentropy")
    cockpit = tui_app.CockpitApp(config_path=cfg_path, workspace=ws)
    scrubbed = cockpit._state_vault.scrub(
        "internal INT-AB12 token plainlowentropy"
    ).text
    assert "INT-AB12" not in scrubbed
    assert "plainlowentropy" not in scrubbed
    assert "[SEC_" in scrubbed


class _HugeStream(httpx.SyncByteStream):
    def __init__(self, chunk: bytes, count: int) -> None:
        self.chunk = chunk
        self.count = count
        self.yielded = 0

    def __iter__(self):
        for _ in range(self.count):
            self.yielded += len(self.chunk)
            yield self.chunk

    def close(self) -> None:
        return None


def test_sec20_webfetch_streams_and_caps_body(tmp_path: Path) -> None:
    stream = _HugeStream(b"x" * 1024, 200)

    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            headers={"content-type": "text/plain; charset=utf-8"},
            stream=stream,
        )

    result = webfetch(
        "https://example.com/huge",
        max_bytes=1024,
        transport=httpx.MockTransport(handler),
        vault=_make_vault(),
        confirm_fn=_always_yes,
        config=_make_config(),
    )
    assert stream.yielded <= 3 * 1024
    assert "truncated at 1024 bytes" in result


def test_sec21_sec32_sec33_web_content_type_binary_and_transport_resolver(
    tmp_path: Path,
) -> None:
    class _CustomTransport(httpx.BaseTransport):
        def __init__(self) -> None:
            self.called = 0

        def handle_request(self, request: httpx.Request) -> httpx.Response:
            self.called += 1
            return httpx.Response(
                200, headers={"content-type": "text/plain"}, text="ok"
            )

    custom = _CustomTransport()
    with pytest.raises(ToolError) as excinfo:
        webfetch(
            "https://example.com/x",
            transport=custom,
            vault=_make_vault(),
            confirm_fn=_always_yes,
            config=_make_config(),
        )
    assert excinfo.value.code == "network_error"
    assert custom.called == 0

    missing_type = httpx.MockTransport(
        lambda _request: httpx.Response(200, content=b"plain text")
    )
    with pytest.raises(ToolError) as excinfo:
        webfetch(
            "https://example.com/no-type",
            transport=missing_type,
            vault=_make_vault(),
            confirm_fn=_always_yes,
            config=_make_config(),
        )
    assert excinfo.value.code == "unsupported_content_type"

    binary = httpx.MockTransport(
        lambda _request: httpx.Response(
            200, headers={"content-type": "text/plain"}, content=b"abc\x00def"
        )
    )
    with pytest.raises(ToolError) as excinfo:
        webfetch(
            "https://example.com/binary",
            transport=binary,
            vault=_make_vault(),
            confirm_fn=_always_yes,
            config=_make_config(),
        )
    assert excinfo.value.code == "unsupported_content_type"

    search_no_type = httpx.MockTransport(
        lambda _request: httpx.Response(200, content=b"<html>none</html>")
    )
    with pytest.raises(ToolError) as excinfo:
        websearch(
            "query",
            transport=search_no_type,
            vault=_make_vault(),
            confirm_fn=_always_yes,
            config=_make_config(),
        )
    assert excinfo.value.code == "unsupported_content_type"


def test_sec22_shell_and_session_tool_arguments_are_rescrubbed(
    tmp_path: Path,
) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    cfg = _make_config()
    guard = PathGuard(ws, config=cfg)
    vault = _make_vault()
    vault.register_secret("SHELLSECRET")
    confirmations: list[str] = []
    with pytest.raises(ToolError) as excinfo:
        execute_tool_call(
            "shell",
            {"command": "Write-Output SHELLSECRET"},
            path_guard=guard,
            vault=vault,
            conn=None,
            session_id="S-sec22",
            config=cfg,
            workspace=ws,
            confirm_fn=lambda prompt: confirmations.append(prompt) or True,
        )
    assert excinfo.value.code == "placeholder_forbidden"
    assert confirmations == []

    fake = _FakeLLM(
        [
            _result(
                tool_calls=[
                    _tool_call(
                        "c1", "shell", {"command": "Write-Output SHELLSECRET"}
                    )
                ]
            ),
            _result("done"),
        ]
    )
    session, _, _ = _make_session(tmp_path, fake, session_id="S-sec22-session")
    session.vault.register_secret("SHELLSECRET")
    try:
        assert session.process_message("jalankan") == "done"
        first_call = json.dumps(
            fake.calls[0]["messages"], ensure_ascii=False
        )
        assert "SHELLSECRET" not in first_call
        tool_messages = [
            msg
            for msg in fake.calls[-1]["messages"]
            if msg.get("role") == "tool"
        ]
        assert tool_messages
        assert "SHELLSECRET" not in json.dumps(tool_messages)
        assert "placeholder_forbidden" in tool_messages[0]["content"]
        assistant_calls = json.dumps(
            [
                msg
                for msg in fake.calls[-1]["messages"]
                if msg.get("role") == "assistant" and msg.get("tool_calls")
            ],
            ensure_ascii=False,
        )
        assert "SHELLSECRET" not in assistant_calls
        assert "[SEC_" in assistant_calls
        rows = session.conn.execute(
            "SELECT content_scrubbed, tool_calls_json_scrubbed "
            "FROM execution_transcript WHERE session_id = ?",
            (session.session_id,),
        ).fetchall()
        assert "SHELLSECRET" not in json.dumps(
            [dict(row) for row in rows], ensure_ascii=False
        )
    finally:
        session.close()


def test_sec23_pinned_prefix_hash_enforced_with_lane_bindings(
    tmp_path: Path,
) -> None:
    ledger_path = tmp_path / "ledger.db"
    fake1 = _FakeLLM(content="ok")
    session1, ws, _ = _make_session(
        tmp_path,
        fake1,
        session_id="S-pin-lane",
        ledger_path=ledger_path,
    )
    try:
        assert session1.process_message("hello") == "ok"
        bindings = session1.conn.execute(
            "SELECT lane, pinned_prefix_hash FROM lane_bindings "
            "WHERE session_id = ?",
            (session1.session_id,),
        ).fetchall()
        assert bindings
    finally:
        session1.close()

    conn = db.connect(ledger_path)
    try:
        conn.execute(
            "UPDATE sessions SET pinned_prefix_hash = ? WHERE session_id = ?",
            ("deadbeef", "S-pin-lane"),
        )
        conn.commit()
    finally:
        conn.close()

    with pytest.raises(RuntimeError, match="pinned prefix"):
        _make_session(
            tmp_path,
            _FakeLLM(content="should not run"),
            workspace=ws,
            session_id="S-pin-lane",
            ledger_path=ledger_path,
        )


def test_sec26_delete_tree_unlinks_link_entries_without_touching_targets(
    tmp_path: Path,
) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    outside_dir = tmp_path / "outside_dir"
    outside_dir.mkdir()
    outside_keep = outside_dir / "keep.txt"
    outside_keep.write_text("KEEP", encoding="utf-8")
    probe = tmp_path / "probe"
    has_junction = _make_junction(outside_dir, probe)
    if has_junction:
        _remove_link(probe)
    tree = ws / "tree"
    tree.mkdir()
    (tree / "a.txt").write_text("A", encoding="utf-8")
    cfg = _make_config()
    guard = PathGuard(ws, config=cfg)
    vault = _make_vault()
    if has_junction:
        link = tree / "linked"
        assert _make_junction(outside_dir, link)
        direct_junction = ws / "direct_junction"
        if _make_junction(outside_dir, direct_junction):
            try:
                with pytest.raises(ToolDenied):
                    delete_path(
                        "direct_junction",
                        recursive=True,
                        guard=guard,
                        vault=vault,
                        config=cfg,
                        workspace=ws,
                        confirm_fn=_always_yes,
                    )
                assert direct_junction.exists()
            finally:
                _remove_link(direct_junction)
        result = delete_path(
            "tree",
            recursive=True,
            guard=guard,
            vault=vault,
            config=cfg,
            workspace=ws,
            confirm_fn=_always_yes,
        )
        assert "deleted directory tree" in result
        assert not tree.exists()
        assert outside_keep.read_text(encoding="utf-8") == "KEEP"

    file_outside = tmp_path / "outside_file.txt"
    file_outside.write_text("OUTFILE", encoding="utf-8")
    direct_link = ws / "direct_link"
    if _make_file_symlink(file_outside, direct_link):
        with pytest.raises(ToolDenied):
            delete_path(
                "direct_link",
                guard=guard,
                vault=vault,
                config=cfg,
                workspace=ws,
                confirm_fn=_always_yes,
            )
        assert direct_link.is_symlink()
        assert file_outside.read_text(encoding="utf-8") == "OUTFILE"
        tree2 = ws / "tree2"
        tree2.mkdir()
        inner_link = tree2 / "inner_link"
        assert _make_file_symlink(file_outside, inner_link)
        delete_path(
            "tree2",
            recursive=True,
            guard=guard,
            vault=vault,
            config=cfg,
            workspace=ws,
            confirm_fn=_always_yes,
        )
        assert not tree2.exists()
        assert file_outside.read_text(encoding="utf-8") == "OUTFILE"


def test_sec31_delta_harness_sensitive_reads_denied_after_normalization(
    tmp_path: Path,
) -> None:
    ws = tmp_path / "ws"
    state = ws / ".delta_harness"
    state.mkdir(parents=True)
    (state / "ledger.db").write_bytes(b"DB")
    (state / "ledger.db-journal").write_bytes(b"JOURNAL")
    (state / "auth.json").write_text('{"key":"x"}', encoding="utf-8")
    (state / "checkpoint.txt").write_text("ARTIFACT-NOTE", encoding="utf-8")
    obf = ws / ".delta_harness\u200b"
    obf.mkdir()
    (obf / "secret.db").write_bytes(b"OBF-DB")
    cfg = _make_config()
    guard = PathGuard(ws, config=cfg)
    vault = _make_vault()
    for path in (
        ".delta_harness/ledger.db",
        ".delta_harness/ledger.db-journal",
        ".delta_harness/auth.json",
        ".delta_harness\u200b/secret.db",
    ):
        check = guard.check(ws / path, operation="read")
        assert check.denied is True
        assert check.reason in {
            "delta_harness_sensitive",
            "auth_store",
        }
        with pytest.raises(ToolDenied):
            read_file(path, guard=guard, vault=vault, config=cfg, workspace=ws)
    allowed = read_file(
        ".delta_harness/checkpoint.txt",
        guard=guard,
        vault=vault,
        config=cfg,
        workspace=ws,
        confirm_fn=_always_yes,
    )
    assert "ARTIFACT-NOTE" in allowed
    with pytest.raises(ToolDenied):
        read_file(
            ".delta_harness/checkpoint.txt",
            guard=guard,
            vault=vault,
            config=cfg,
            workspace=ws,
            confirm_fn=lambda _prompt: False,
        )
    with pytest.raises(ToolDenied):
        write_file(
            ".delta_harness/checkpoint.txt",
            "CHANGED",
            guard=guard,
            vault=vault,
            config=cfg,
            workspace=ws,
            confirm_fn=_always_yes,
        )


def test_sec29_open_verified_defers_create_and_existing_truncate(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    guard = PathGuard(ws, config=_make_config())
    target = ws / "new.txt"
    calls: list[int] = []
    real_open = os.open

    def spy(raw, flags, mode=0o777):
        calls.append(flags)
        return real_open(raw, flags, mode)

    monkeypatch.setattr(os, "open", spy)
    with open_verified(target, "w", guard=guard, operation="write") as handle:
        handle.write("first")
    assert calls
    assert calls[0] & os.O_CREAT == 0
    assert any(
        (flags & (os.O_CREAT | os.O_EXCL)) == (os.O_CREAT | os.O_EXCL)
        for flags in calls[1:]
    )
    assert target.read_text(encoding="utf-8") == "first"

    calls.clear()
    with open_verified(target, "w", guard=guard, operation="write") as handle:
        handle.write("second")
    assert calls
    assert all((flags & os.O_CREAT) == 0 for flags in calls)
    assert target.read_text(encoding="utf-8") == "second"

    outside = tmp_path / "outside_empty.txt"
    dangling = ws / "dangling.txt"
    if _make_file_symlink(outside, dangling):
        with pytest.raises(ToolDenied):
            with open_verified(
                dangling, "w", guard=guard, operation="write"
            ) as handle:
                handle.write("BAD")
        assert not outside.exists()


def test_sec17_write_file_detects_parent_swap_during_mkdir(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    cfg = _make_config()
    guard = PathGuard(ws, config=cfg)
    vault = _make_vault()
    target_parent = ws / "sub"
    real_mkdir = Path.mkdir

    def swapped_mkdir(self: Path, *args: Any, **kwargs: Any) -> None:
        if self == target_parent:
            real_mkdir(self, *args, **kwargs)
            os.rmdir(self)
            if not _make_junction(outside, self):
                raise RuntimeError("cannot create junction")
            return
        real_mkdir(self, *args, **kwargs)

    monkeypatch.setattr(Path, "mkdir", swapped_mkdir)
    try:
        with pytest.raises(ToolDenied):
            write_file(
                "sub/new.txt",
                "data",
                guard=guard,
                vault=vault,
                config=cfg,
                workspace=ws,
                confirm_fn=_always_yes,
            )
        assert not (outside / "new.txt").exists()
    finally:
        _remove_link(target_parent)
