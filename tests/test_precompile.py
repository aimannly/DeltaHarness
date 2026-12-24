"""Tests for the Tier 0 deterministic pre-compiler (FR-04)."""

from __future__ import annotations

import json
import time
from pathlib import Path

import pytest

from delta_harness.compiler import precompile as precompile_mod
from delta_harness.compiler.precompile import (
    dedup_identical_lines,
    json_list_to_tsv,
    precompile,
    prune_stack_traces,
    tier0_compress,
)
from delta_harness.compiler.vault import LocalTokenVault, ScrubbedText
from delta_harness.ledger import db

GHP = "ghp_" + "A1b2C3d4E5f6G7h8I9j0K1l2M3n4O5p6Q7r8"


def make_vault() -> LocalTokenVault:
    return LocalTokenVault(
        include_repo_git_shas=False, include_lockfile_hashes=False
    )


@pytest.fixture
def ledger(tmp_path: Path):
    path = tmp_path / "ledger.db"
    db.init_ledger_db(path)
    conn = db.connect(path)
    db.insert_session(conn, session_id="S-1", pinned_prefix_hash="hash")
    conn.commit()
    try:
        yield conn
    finally:
        conn.close()


def test_precompile_returns_scrubbed_text_outputs() -> None:
    vault = make_vault()
    result = precompile("plain output\nsecond line", vault)
    assert isinstance(result.artifact, ScrubbedText)
    assert isinstance(result.compiled, ScrubbedText)
    assert result.raw_bytes > 0
    assert result.compiled_bytes > 0
    assert result.artifact.text == "plain output\nsecond line"


def test_secret_split_by_ansi_scrubbed_in_full_artifact_before_tier0(
    ledger,
) -> None:
    vault = make_vault()
    split_secret = GHP[:8] + "\x1b[31m" + GHP[8:20] + "\x1b[0m" + GHP[20:]
    raw_output = "\n".join(
        [
            f"line one token={split_secret}",
            "\x1b[32mline two\x1b[0m",
            "line three",
        ]
    )
    result = precompile(raw_output, vault, conn=ledger, session_id="S-1")
    assert GHP not in result.artifact.text
    assert GHP not in result.compiled.text
    assert "\x1b[" not in result.artifact.text
    assert "[SEC_01]" in result.artifact.text
    assert result.artifact_sha256 is not None

    # The full pre-Tier-0 artifact is stored in SQLite, already scrubbed.
    row = ledger.execute(
        "SELECT content_scrubbed FROM file_blobs WHERE content_sha256 = ?",
        (result.artifact_sha256,),
    ).fetchone()
    assert row is not None
    stored = row["content_scrubbed"]
    assert GHP not in stored
    assert "\x1b[" not in stored
    assert "[SEC_01]" in stored
    # Artifact must preserve pre-Tier-0 detail (all three lines).
    assert "line one" in stored and "line three" in stored


def test_artifact_is_persisted_before_tier0_compression(ledger, monkeypatch) -> None:
    vault = make_vault()
    order: list[str] = []
    original_store = precompile_mod._store_artifact
    original_tier0 = precompile_mod.tier0_compress

    def spy_store(conn: sqlite3.Connection, artifact: ScrubbedText, digest: str, session_id: str | None = None) -> None:
        order.append("store")
        return original_store(conn, artifact, digest, session_id)
        order.append("store")
        return original_store(conn, artifact, digest)

    def spy_tier0(text):
        order.append("tier0")
        return original_tier0(text)

    monkeypatch.setattr(precompile_mod, "_store_artifact", spy_store)
    monkeypatch.setattr(precompile_mod, "tier0_compress", spy_tier0)

    raw = "\n".join(["same line"] * 10)
    precompile(raw, vault, conn=ledger, session_id="S-1")
    assert order == ["store", "tier0"]

    row = ledger.execute("SELECT content_scrubbed FROM file_blobs").fetchone()
    # Stored artifact is the uncompressed (pre-Tier-0) text, dedup not applied.
    assert row["content_scrubbed"].count("same line") == 10
    assert "[x10 identical lines]" not in row["content_scrubbed"]


def test_dedup_identical_lines() -> None:
    raw = "\n".join(["ERROR failed"] * 47 + ["done"])
    compiled, changed = dedup_identical_lines(raw)
    assert changed is True
    assert "[x47 identical lines]" in compiled
    assert compiled.count("ERROR failed") == 1
    assert compiled.endswith("done")


def test_dedup_keeps_distinct_lines() -> None:
    raw = "a\nb\nc"
    compiled, changed = dedup_identical_lines(raw)
    assert changed is False
    assert compiled == raw


def test_dedup_ignores_timestamp_prefix_and_records_bounds() -> None:
    lines = [
        f"2026-12-23 10:00:{second:02d},123 INFO retry heartbeat"
        for second in range(47)
    ]
    lines.append("2026-12-23 10:00:47,000 INFO done")
    raw = "\n".join(lines)
    compiled, changed = dedup_identical_lines(raw)
    assert changed is True
    assert compiled.count("INFO retry heartbeat") == 1
    assert "[x47 identical lines]" in compiled
    assert "first_ts=2026-12-23 10:00:00,123" in compiled
    assert "last_ts=2026-12-23 10:00:46,123" in compiled
    assert "2026-12-23 10:00:47,000 INFO done" in compiled


def test_dedup_does_not_merge_timestamped_with_plain_lines() -> None:
    raw = "2026-12-23T10:00:00Z ERROR failed\nERROR failed"
    compiled, changed = dedup_identical_lines(raw)
    assert changed is False
    assert compiled == raw


def test_dedup_merges_nonconsecutive_timestamped_lines_and_keeps_bounds() -> None:
    raw = "\n".join(
        [
            "2026-03-14T08:15:01.250Z WARN queue lag threshold reached=42",
            "2026-03-14T08:15:02.100Z INFO worker-7 acknowledged batch 91",
            "2026-03-14T08:15:03.750Z WARN queue lag threshold reached=42",
            "2026-03-14T08:15:04.900Z INFO lease renewed shard=west",
            "2026-03-14T08:15:05.000Z WARN queue lag threshold reached=42",
        ]
    )
    compiled, changed = dedup_identical_lines(raw)
    assert changed is True
    assert compiled.count("queue lag threshold reached=42") == 1
    assert "[x3 identical lines]" in compiled
    assert "first_ts=2026-03-14T08:15:01.250Z" in compiled
    assert "last_ts=2026-03-14T08:15:05.000Z" in compiled
    lines = compiled.split("\n")
    assert len(lines) == 3
    assert lines[0].startswith(
        "2026-03-14T08:15:01.250Z WARN queue lag threshold reached=42"
    )
    assert lines[1] == (
        "2026-03-14T08:15:02.100Z INFO worker-7 acknowledged batch 91"
    )
    assert lines[2] == "2026-03-14T08:15:04.900Z INFO lease renewed shard=west"


def test_dedup_does_not_merge_nonconsecutive_plain_lines() -> None:
    raw = "\n".join(
        [
            "cache warmup started",
            "loading shard alpha",
            "cache warmup started",
            "loading shard beta",
            "cache warmup started",
        ]
    )
    compiled, changed = dedup_identical_lines(raw)
    assert changed is False
    assert compiled == raw


def test_dedup_merges_consecutive_plain_lines_only() -> None:
    raw = "\n".join(["alpha", "beta", "beta", "gamma", "alpha"])
    compiled, changed = dedup_identical_lines(raw)
    assert changed is True
    assert compiled == "alpha\nbeta [x2 identical lines]\ngamma\nalpha"


def test_dedup_leaves_repeated_python_source_unchanged() -> None:
    raw = "\n".join(
        [
            "def first(items):",
            "    total = 0",
            "    for item in items:",
            "        total += item",
            "    return total",
            "",
            "def second(items):",
            "    total = 0",
            "    for item in items:",
            "        total += item",
            "    return total",
        ]
    )
    compiled, changed = dedup_identical_lines(raw)
    assert changed is False
    assert compiled == raw
    tier0, transformations = tier0_compress(raw)
    assert tier0 == raw
    assert transformations == ()


def test_dedup_leaves_repeated_yaml_source_unchanged() -> None:
    raw = "\n".join(
        [
            "services:",
            "  api:",
            "    enabled: true",
            "    retries: 3",
            "  worker:",
            "    enabled: true",
            "    retries: 3",
            "  scheduler:",
            "    enabled: true",
            "    retries: 3",
        ]
    )
    compiled, changed = dedup_identical_lines(raw)
    assert changed is False
    assert compiled == raw
    tier0, transformations = tier0_compress(raw)
    assert tier0 == raw
    assert transformations == ()


def test_dedup_keeps_traceback_verbatim_while_merging_outer_lines() -> None:
    raw = "\n".join(
        [
            "2026-04-02 09:00:01,100 ERROR upstream call failed code=503",
            "2026-04-02 09:00:01,200 INFO retrying upstream call",
            "Traceback (most recent call last):",
            '  File "/srv/payments/ledger.py", line 118, in settle',
            "    post_entry(entry)",
            '  File "/srv/payments/ledger.py", line 118, in settle',
            "    post_entry(entry)",
            "payments.LedgerConflict: duplicate entry 771",
            "2026-04-02 09:00:02,400 ERROR upstream call failed code=503",
            "2026-04-02 09:00:02,500 INFO retrying upstream call",
            "2026-04-02 09:00:03,000 ERROR upstream call failed code=503",
        ]
    )
    compiled, changed = dedup_identical_lines(raw)
    assert changed is True
    lines = compiled.split("\n")
    assert len(lines) == 8
    assert lines[0].startswith(
        "2026-04-02 09:00:01,100 ERROR upstream call failed code=503"
    )
    assert "[x3 identical lines]" in lines[0]
    assert "first_ts=2026-04-02 09:00:01,100" in lines[0]
    assert "last_ts=2026-04-02 09:00:03,000" in lines[0]
    assert lines[1] == (
        "2026-04-02 09:00:01,200 INFO retrying upstream call "
        "[x2 identical lines] "
        "(first_ts=2026-04-02 09:00:01,200, last_ts=2026-04-02 09:00:02,500)"
    )
    assert lines[2] == "Traceback (most recent call last):"
    assert lines[3] == '  File "/srv/payments/ledger.py", line 118, in settle'
    assert lines[4] == "    post_entry(entry)"
    assert lines[5] == '  File "/srv/payments/ledger.py", line 118, in settle'
    assert lines[6] == "    post_entry(entry)"
    assert lines[7] == "payments.LedgerConflict: duplicate entry 771"


def test_dedup_preserves_timestamped_traceback_lines_verbatim() -> None:
    prefix = "2026-06-07 01:02:03,100 ERROR "
    raw = "\n".join(
        [
            "2026-06-07 01:02:03,000 WARN retry scheduled",
            prefix + "Traceback (most recent call last):",
            prefix + '  File "/opt/worker/runner.py", line 17, in execute',
            prefix + "    dispatch(task)",
            prefix + '  File "/opt/worker/runner.py", line 17, in execute',
            prefix + "    dispatch(task)",
            prefix + "worker.TaskAborted: lease expired",
            "2026-06-07 01:02:04,000 WARN retry scheduled",
        ]
    )
    compiled, changed = dedup_identical_lines(raw)
    assert changed is True
    lines = compiled.split("\n")
    assert len(lines) == 7
    assert "[x2 identical lines]" in lines[0]
    assert sum("File \"/opt/worker/runner.py\"" in line for line in lines) == 2
    assert sum("dispatch(task)" in line for line in lines) == 2
    assert lines[-1] == prefix + "worker.TaskAborted: lease expired"


def test_timestamped_log_reduction_and_latency_target() -> None:
    vault = make_vault()
    parts = [
        f"2026-12-23T10:00:{index % 60:02d}Z WARNING retry connection to db pool"
        for index in range(900)
    ]
    parts.extend(
        f"2026-12-23T10:01:{index % 60:02d}Z INFO distinct event {index}"
        for index in range(20)
    )
    raw = "\n".join(parts)
    precompile(raw, vault)  # warm-up
    timings: list[float] = []
    result = None
    for _ in range(5):
        started = time.perf_counter()
        result = precompile(raw, vault)
        timings.append((time.perf_counter() - started) * 1000.0)
    assert result is not None
    best_ms = min(timings)
    assert "[x900 identical lines]" in result.compiled.text
    assert "first_ts=2026-12-23T10:00:00Z" in result.compiled.text
    assert "last_ts=2026-12-23T10:00:59Z" in result.compiled.text
    assert result.reduction_pct >= 50.0
    assert best_ms < 50.0, f"Tier 0 too slow: {best_ms:.2f} ms"


def test_timestamped_log_full_artifact_stays_inspectable(ledger) -> None:
    from delta_harness.tools.receipts import create_receipt, inspect_receipt

    vault = make_vault()
    lines = [
        f"2026-12-23 10:00:{second:02d} INFO retry heartbeat"
        for second in range(40)
    ]
    raw = "\n".join(lines)
    receipt = create_receipt(
        ledger,
        vault,
        session_id="S-1",
        tool_name="shell",
        command_or_target="pytest",
        raw_output=raw,
        exit_code=1,
    )
    assert "[x40 identical lines]" in receipt.compiled_scrubbed.text
    assert "first_ts=2026-12-23 10:00:00" in receipt.compiled_scrubbed.text
    assert "last_ts=2026-12-23 10:00:39" in receipt.compiled_scrubbed.text
    inspected = inspect_receipt(
        ledger,
        receipt.receipt_id,
        vault=vault,
        session_id="S-1",
        lines=60,
    )
    assert "2026-12-23 10:00:00 INFO retry heartbeat" in inspected.text
    assert "2026-12-23 10:00:39 INFO retry heartbeat" in inspected.text
    assert inspected.text.count("INFO retry heartbeat") == 40


def test_stack_trace_pruning_keeps_repo_frames_and_root_exception() -> None:
    raw = "\n".join(
        [
            "Traceback (most recent call last):",
            '  File "D:/repo/src/app/service.py", line 84, in handle',
            "    return repo.load()",
            '  File "D:/repo/.venv/Lib/site-packages/requests/api.py", line 59, in request',
            "    return self.request('GET', url, **kwargs)",
            '  File "D:/repo/.venv/Lib/site-packages/requests/sessions.py", line 592, in request',
            "    resp = self.send(prep, **send_kwargs)",
            '  File "C:/node_modules/express/lib/router.js", line 12, in handle',
            '  File "D:/repo/src/app/repo.py", line 40, in load',
            "    raise AssertionError('bad row')",
            "AssertionError: bad row",
        ]
    )
    pruned, changed = prune_stack_traces(raw)
    assert changed is True
    assert 'service.py", line 84' in pruned
    assert 'repo.py", line 40' in pruned
    assert "AssertionError: bad row" in pruned
    assert "site-packages/requests/api.py" not in pruned
    assert "site-packages/requests/sessions.py" not in pruned
    assert "node_modules/express/lib/router.js" not in pruned
    collapse_lines = [line for line in pruned.split("\n") if "library frames collapsed" in line]
    assert len(collapse_lines) == 1
    assert "site-packages=2" in collapse_lines[0]
    assert "node_modules=1" in collapse_lines[0]


def test_json_list_to_tsv_homogeneous() -> None:
    payload = [
        {"id": 1, "name": "alpha", "status": "ok"},
        {"id": 2, "name": "beta", "status": "failed"},
        {"id": 3, "name": "gamma", "status": "ok"},
    ]
    raw = json.dumps(payload, indent=2)
    compiled, changed = json_list_to_tsv(raw)
    assert changed is True
    lines = compiled.split("\n")
    assert lines[0] == "# schema: id\tname\tstatus"
    assert lines[1] == "1\talpha\tok"
    assert lines[3] == "3\tgamma\tok"
    assert len(compiled) < len(raw)


def test_json_list_to_tsv_skips_non_homogeneous_or_non_list() -> None:
    heterogeneous = json.dumps([{"a": 1}, {"b": 2}])
    assert json_list_to_tsv(heterogeneous) == (heterogeneous, False)

    scalars = json.dumps([1, 2, 3])
    assert json_list_to_tsv(scalars) == (scalars, False)

    not_json = "[not json"
    assert json_list_to_tsv(not_json) == (not_json, False)


def _synthetic_large_log(lines: int = 600) -> str:
    """Build a >500-line log with repeated noise, library frames and JSON."""
    parts: list[str] = ["\x1b[36m=== test session started ===\x1b[0m"]
    # 320 identical warning lines -> dedup.
    parts.extend(["\x1b[33mWARNING retrying connection to db pool\x1b[0m"] * 320)
    # Repeated block of 12 lines x 12 -> dedup blocks are consecutive only, so
    # make another 120 identical info lines.
    parts.extend(["INFO heartbeat ok"] * 120)
    # Stack trace with many library frames.
    parts.append("Traceback (most recent call last):")
    parts.append('  File "D:/repo/src/app/handler.py", line 42, in run')
    for i in range(30):
        parts.append(
            f'  File "D:/repo/.venv/Lib/site-packages/lib/mod{i}.py", line {i + 1}, in call'
        )
    parts.append("ValueError: invalid payload")
    # Homogeneous JSON list (pretty printed) as a single logical line block.
    records = [
        {"id": i, "file": f"src/module_{i}.py", "status": "failed", "line": i * 3}
        for i in range(30)
    ]
    parts.append(json.dumps(records, indent=2))
    # Pad to guarantee >500 lines total.
    while sum(part.count("\n") + 1 for part in parts) < lines:
        parts.append("INFO extra trailing noise line with    repeated   spaces")
    return "\n".join(parts)


def test_large_synthetic_log_reduction_and_latency() -> None:
    vault = make_vault()
    raw = _synthetic_large_log(600)
    assert raw.count("\n") + 1 > 500

    # Warm up so first-call import/regex compilation does not skew the metric.
    precompile(raw, vault)

    timings: list[float] = []
    result = None
    for _ in range(5):
        started = time.perf_counter()
        result = precompile(raw, vault)
        timings.append((time.perf_counter() - started) * 1000.0)
    assert result is not None
    best_ms = min(timings)
    print(
        f"\nTier 0 latency ms (best of 5): {best_ms:.2f} "
        f"(all={[round(t, 2) for t in timings]})"
    )
    print(
        f"Tier 0 reduction: raw={result.raw_bytes}B compiled={result.compiled_bytes}B "
        f"= {result.reduction_pct:.1f}%"
    )

    assert result.reduction_pct >= 50.0, result.reduction_pct
    # Hard target is < 50 ms per tool call; allow a modest CI/Windows margin.
    assert best_ms < 100.0, f"Tier 0 too slow: {best_ms:.2f} ms"
    assert result.latency_ms < 100.0

    compiled = result.compiled.text
    assert "[x320 identical lines]" in compiled
    assert "[x120 identical lines]" in compiled
    assert "library frames collapsed" in compiled
    assert "# schema: id\tfile\tstatus\tline" in compiled
    assert "\x1b[" not in compiled
    assert "handler.py\", line 42" in compiled
    assert "ValueError: invalid payload" in compiled
    assert "json_to_tsv" in result.transformations
    assert "stack_trace_prune" in result.transformations
    assert "dedup_lines" in result.transformations


def test_tier0_compress_reports_no_change_on_clean_text() -> None:
    compiled, transformations = tier0_compress("alpha\nbeta\ngamma")
    assert compiled == "alpha\nbeta\ngamma"
    assert transformations == ()


def test_precompile_secret_in_json_and_log_is_scrubbed_everywhere() -> None:
    vault = make_vault()
    records = [
        {"id": i, "token": GHP, "note": "ok"} for i in range(5)
    ]
    raw = "Authorization: Bearer " + GHP + "\n" + json.dumps(records, indent=2)
    result = precompile(raw, vault)
    assert GHP not in result.artifact.text
    assert GHP not in result.compiled.text
    assert "[SEC_" in result.compiled.text
    assert "token" in result.compiled.text  # JSON converted to TSV still scrubbed
