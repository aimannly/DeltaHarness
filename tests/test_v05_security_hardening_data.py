"""Regression tests for SEC-34..SEC-43 data/telemetry/matcher hardening."""

from __future__ import annotations

import asyncio
import csv
import hashlib
import io
import json
import uuid
from datetime import date
from pathlib import Path
from typing import Any

import httpx
import pytest

from delta_harness import usage as usage_mod
from delta_harness.compiler.ignore_patterns import is_watched_ignored
from delta_harness.compiler.vault import LocalTokenVault, ScrubbedText
from delta_harness.config import load_config
from delta_harness.ledger import capsule, db
from delta_harness.router import NineRouterClient
from delta_harness.tools import (
    PathGuard,
    ToolError,
    glob_files,
    list_dir,
    ripgrep,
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


def test_sec34_router_request_id_uuid_is_not_over_redacted(tmp_path: Path) -> None:
    calls: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request)
        return httpx.Response(
            200,
            json={
                "id": "r-1",
                "model": "kenari/test-executor",
                "choices": [
                    {
                        "message": {"role": "assistant", "content": "ok"},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {
                    "prompt_tokens": 100,
                    "completion_tokens": 5,
                    "prompt_tokens_details": {"cached_tokens": 50},
                },
            },
        )

    usage_db = tmp_path / "usage.db"
    vault = _make_vault()
    client = NineRouterClient(
        _make_config(),
        usage_db_path=usage_db,
        vault=vault,
        transport=httpx.MockTransport(handler),
        retry_backoff_sec=0.0,
    )
    request_id = f"req-{uuid.uuid4().hex}"
    asyncio.run(
        client.chat(
            [{"role": "user", "content": "hi"}],
            request_id=request_id,
            model="kenari/test-executor",
        )
    )
    assert calls
    conn = db.connect(usage_db)
    try:
        row = conn.execute(
            "SELECT request_id FROM llm_usage_events WHERE source = ?",
            ("delta_harness",),
        ).fetchone()
    finally:
        conn.close()
    assert row is not None
    assert row["request_id"] == request_id
    hexpart = request_id.removeprefix("req-")
    assert vault.scrub(request_id).text == request_id
    assert hexpart not in vault.scrub(hexpart).text


def test_sec40_usage_csv_neutralizes_formula_cells() -> None:
    dangerous = ["=cmd|' /C calc'!A0", "+SUM(A1)", "-2+3", "@SUM(A1)", "\t=1"]
    rows = []
    for value in dangerous:
        rows.append(
            usage_mod.UsageRow(
                date="2026-01-01",
                source="delta_harness",
                provider=value,
                model="m",
                agent_tier="executor",
                requests=1,
                input_tokens=1,
                cached_tokens=0,
                output_tokens=1,
                cost_usd=0.0,
                cost_idr=0.0,
                usd_idr_rate=1.0,
                rate_date="2026-01-01",
                usage_status="exact",
            )
        )
    report = usage_mod.UsageReport(
        days=1,
        start_date="2026-01-01",
        end_date="2026-01-01",
        rows=tuple(rows),
        totals=usage_mod.UsageTotals(
            requests=len(rows),
            input_tokens=len(rows),
            cached_tokens=0,
            output_tokens=len(rows),
            cost_usd=0.0,
            cost_idr=0.0,
        ),
    )
    rendered = usage_mod.format_usage_csv(report)
    parsed = list(csv.DictReader(io.StringIO(rendered)))
    assert len(parsed) == len(rows)
    for line, value in zip(parsed, dangerous):
        assert line["provider"] == "'" + value


def test_sec41_ripgrep_rejects_null_and_oversized_patterns(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    (ws / "a.txt").write_text("alpha\n", encoding="utf-8")
    cfg = _make_config()
    guard = PathGuard(ws, config=cfg)
    for pattern in ("alpha\x00beta", "a" * 2049):
        with pytest.raises(ToolError) as excinfo:
            ripgrep(
                pattern,
                guard=guard,
                vault=_make_vault(),
                config=cfg,
                workspace=ws,
            )
        assert excinfo.value.code == "invalid_arguments"


def test_sec42_db_usage_export_and_capsule_rescrub(tmp_path: Path) -> None:
    vault = _make_vault()
    vault.register_secret("DBSECRET")
    patterns = tmp_path / "patterns.toml"
    patterns.write_text(
        '[[patterns]]\nname = "int"\nregex = "INT-[A-Z0-9]{4}"\n',
        encoding="utf-8",
    )
    vault.reload_custom_patterns(patterns, replace_file=True)

    ledger_path = tmp_path / "ledger.db"
    db.init_ledger_db(ledger_path)
    conn = db.connect(ledger_path)
    try:
        db.insert_session(conn, session_id="S-db", pinned_prefix_hash="h")
        db.insert_execution_transcript(
            conn,
            session_id="S-db",
            epoch_number=1,
            turn_index=1,
            role="assistant",
            content_scrubbed=ScrubbedText._trusted("clean"),
        )
        db.insert_file_registry(
            conn,
            session_id="S-db",
            file_id="f1",
            canonical_path=ScrubbedText._trusted("a.txt"),
        )
        digest = hashlib.sha256(b"content").hexdigest()
        db.insert_file_blob(
            conn,
            session_id="S-db",
            content_sha256=digest,
            content_scrubbed=ScrubbedText._trusted("blob"),
        )
        db.insert_file_ledger(
            conn,
            session_id="S-db",
            file_id="f1",
            content_sha256=digest,
            zoom_level="L0",
            visible_line_ranges="",
        )
        conn.execute(
            "UPDATE execution_transcript SET content_scrubbed = ? "
            "WHERE session_id = 'S-db'",
            ("raw DBSECRET INT-AB12",),
        )
        conn.commit()
        exported = db.export_audit(conn, session_id="S-db", vault=vault)
        dumped = json.dumps(exported)
        assert "DBSECRET" not in dumped
        assert "INT-AB12" not in dumped
        assert "[SEC_" in dumped
        assert exported["files"][0]["content_sha256"] == digest

        layer = capsule.build_window_layer(
            conn,
            "S-db",
            "executor",
            1,
            vault=vault,
        )
        message = layer.messages[-1]
        assert "DBSECRET" not in str(message)
        assert "INT-AB12" not in str(message)
        assert "[SEC_" in str(message)
    finally:
        conn.close()

    usage_path = tmp_path / "usage.db"
    db.init_global_usage_db(usage_path)
    uconn = db.connect(usage_path)
    try:
        db.insert_usage_event(
            uconn,
            request_id="req-db",
            project_hash="proj",
            session_id="S-u",
            execution_mode="coding",
            agent_tier="executor",
            provider="provider DBSECRET",
            model_id="model INT-AB12",
            recorded_date=date.today().isoformat(),
            vault=vault,
        )
        uconn.commit()
        row = uconn.execute(
            "SELECT provider, model_id FROM llm_usage_events"
        ).fetchone()
        assert "DBSECRET" not in json.dumps(dict(row))
        assert "INT-AB12" not in json.dumps(dict(row))
        assert "[SEC_" in row["provider"]
    finally:
        uconn.close()


def test_sec43_glob_matcher_supports_classes_braces_and_doc_semantics(
    tmp_path: Path,
) -> None:
    assert is_watched_ignored("src/app.py", ["src/**/*.{py,js}"])
    assert is_watched_ignored("src/nested/util.js", ["src/**/*.{py,js}"])
    assert not is_watched_ignored("src/app.txt", ["src/**/*.{py,js}"])
    assert is_watched_ignored("src/a1.py", ["src/[ab][0-9].py"])
    assert not is_watched_ignored("src/c1.py", ["src/[ab][0-9].py"])
    assert is_watched_ignored("src/c9.py", ["src/[!ab]*.py"])
    assert not is_watched_ignored("src/a9.py", ["src/[!ab]*.py"])
    assert not is_watched_ignored("src/a1.py", ["src/[ab].py"])

    ws = tmp_path / "ws"
    (ws / "src").mkdir(parents=True)
    (ws / "src" / "a1.py").write_text("a = 1\n", encoding="utf-8")
    (ws / "src" / "b2.ts").write_text("b = 2\n", encoding="utf-8")
    (ws / "src" / "c3.py").write_text("c = 3\n", encoding="utf-8")
    cfg = _make_config()
    guard = PathGuard(ws, config=cfg)
    vault = _make_vault()
    matches = glob_files(
        "src/**/*.{py,ts}",
        guard=guard,
        vault=vault,
        config=cfg,
        workspace=ws,
    )
    assert matches.splitlines() == ["src/a1.py", "src/b2.ts", "src/c3.py"]
    listed = list_dir(
        "src",
        guard=guard,
        vault=vault,
        config=cfg,
        workspace=ws,
    )
    assert "src/a1.py" in listed
    assert "a1.py" not in listed.splitlines()
