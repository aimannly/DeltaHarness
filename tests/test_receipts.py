"""Tests for Action Receipts (RCPT-XX) and bounded rehydration (FR-03)."""

from __future__ import annotations

from pathlib import Path

import pytest

from delta_harness.compiler.vault import LocalTokenVault, ScrubbedText
from delta_harness.ledger import db
from delta_harness.ledger.file_ledger import FileRefNotFound
from delta_harness.tools import receipts
from delta_harness.tools.receipts import (
    ReceiptNotFound,
    ReceiptStore,
    create_receipt,
    format_receipt_pointer,
    inspect_receipt,
    parse_line_range,
    rehydrate_ref,
)

GHP = "ghp_" + "A1b2C3d4E5f6G7h8I9j0K1l2M3n4O5p6Q7r8"


@pytest.fixture
def vault() -> LocalTokenVault:
    return LocalTokenVault(
        include_repo_git_shas=False, include_lockfile_hashes=False
    )


@pytest.fixture
def ledger(tmp_path: Path):
    path = tmp_path / "ledger.db"
    db.init_ledger_db(path)
    conn = db.connect(path)
    db.insert_session(conn, session_id="S-1", pinned_prefix_hash="prefix-hash")
    conn.commit()
    try:
        yield conn
    finally:
        conn.close()


def test_create_receipt_builds_rcpt_pointer_and_row(ledger, vault) -> None:
    raw_output = "\n".join(
        [
            "============================= test session starts =============================",
            "collected 16 items",
            "tests/test_auth.py ........F.......",
            "=================================== FAILURES ===================================",
            "__________________________________ test_login __________________________________",
            "    assert response.status_code == 200",
            "E   AssertionError: expected 200, got 401",
            "tests/auth.py:84: AssertionError",
            "1 failed, 15 passed in 2.14s",
        ]
    )
    receipt = create_receipt(
        ledger,
        vault,
        session_id="S-1",
        tool_name="shell",
        command_or_target="pytest tests/auth -q",
        raw_output=raw_output,
        exit_code=1,
    )
    assert receipt.receipt_id == "RCPT-01"
    assert isinstance(receipt.artifact_scrubbed, ScrubbedText)
    assert isinstance(receipt.compiled_scrubbed, ScrubbedText)
    assert receipt.raw_bytes == len(raw_output.encode("utf-8"))
    assert receipt.compiled_bytes > 0
    assert receipt.compiled_bytes <= receipt.raw_bytes
    assert receipt.exit_code == 1
    assert receipt.top_error is not None
    assert "AssertionError" in receipt.top_error

    pointer_lines = receipt.pointer.split("\n")
    assert 1 <= len(pointer_lines) <= 3
    assert pointer_lines[0].startswith("[RCPT-01]")
    assert "pytest tests/auth -q" in receipt.pointer
    assert "exit: 1" in receipt.pointer
    assert "AssertionError" in receipt.pointer
    assert f"raw_bytes: {receipt.raw_bytes}" in receipt.pointer
    assert f"compiled_bytes: {receipt.compiled_bytes}" in receipt.pointer

    row = ledger.execute(
        "SELECT * FROM action_receipts WHERE session_id = ? AND receipt_id = ?",
        ("S-1", "RCPT-01"),
    ).fetchone()
    assert row is not None
    assert row["tool_name"] == "shell"
    assert row["exit_code"] == 1
    assert row["raw_bytes"] == receipt.raw_bytes
    assert row["compiled_bytes"] == receipt.compiled_bytes
    assert row["summary_pointer"] == receipt.pointer
    assert "AssertionError" in row["top_error"]
    # Full pre-Tier-0 artifact is stored (uncompressed detail available).
    assert "collected 16 items" in row["artifact_scrubbed"]
    assert "1 failed, 15 passed" in row["artifact_scrubbed"]


def test_receipt_ids_increment_per_session(ledger, vault) -> None:
    first = create_receipt(
        ledger,
        vault,
        session_id="S-1",
        tool_name="shell",
        command_or_target="echo one",
        raw_output="one",
    )
    second = create_receipt(
        ledger,
        vault,
        session_id="S-1",
        tool_name="shell",
        command_or_target="echo two",
        raw_output="two",
    )
    assert first.receipt_id == "RCPT-01"
    assert second.receipt_id == "RCPT-02"
    assert second.pointer.startswith("[RCPT-02]")


def test_receipt_without_explicit_exit_code(ledger, vault) -> None:
    receipt = create_receipt(
        ledger,
        vault,
        session_id="S-1",
        tool_name="grep",
        command_or_target="rg TODO src",
        raw_output="src/app.py:12: TODO fix\nsrc/app.py:19: TODO later",
    )
    assert "exit: n/a" in receipt.pointer
    assert receipt.exit_code is None


def test_receipt_top_error_uses_last_exception_line_of_chained_traceback(
    ledger, vault
) -> None:
    prefix = "2026-07-08 09:10:11,000 ERROR "
    raw_output = "\n".join(
        [
            prefix + "Traceback (most recent call last):",
            prefix + '  File "/srv/billing/worker.py", line 44, in run',
            prefix + "    settle(invoice)",
            prefix + "worker.LedgerMismatch: debit total mismatch",
            prefix
            + "During handling of the above exception, another exception occurred:",
            prefix + "Traceback (most recent call last):",
            prefix + '  File "/srv/billing/worker.py", line 61, in settle',
            prefix + '    raise RetryableFailure("queue closed")',
            prefix + "worker.RetryableFailure: queue closed",
            "2026-07-08 09:10:12,000 INFO shutdown requested",
        ]
    )
    receipt = create_receipt(
        ledger,
        vault,
        session_id="S-1",
        tool_name="shell",
        command_or_target="worker --queue billing",
        raw_output=raw_output,
        exit_code=1,
    )
    assert receipt.top_error == "worker.RetryableFailure: queue closed"
    assert "top_err: worker.RetryableFailure: queue closed" in receipt.pointer
    row = ledger.execute(
        "SELECT top_error FROM action_receipts WHERE receipt_id = ?",
        (receipt.receipt_id,),
    ).fetchone()
    assert row["top_error"] == "worker.RetryableFailure: queue closed"


def test_receipt_top_error_custom_exception_and_multiline_message(
    ledger, vault
) -> None:
    raw_output = "\n".join(
        [
            "Traceback (most recent call last):",
            '  File "/opt/jobs/dispatch.py", line 73, in process',
            "    raise QuotaExceeded(job_id)",
            "jobs.errors.QuotaExceeded: quota exhausted for tenant 19",
            "    retry_after=120s",
            "2026-07-08 01:02:03,000 WARN follow-up job queued",
        ]
    )
    receipt = create_receipt(
        ledger,
        vault,
        session_id="S-1",
        tool_name="shell",
        command_or_target="python -m jobs dispatch",
        raw_output=raw_output,
        exit_code=1,
    )
    assert receipt.top_error == "jobs.errors.QuotaExceeded: quota exhausted for tenant 19"


def test_receipt_top_error_ignores_unrelated_log_after_truncated_traceback(
    ledger, vault
) -> None:
    raw_output = "\n".join(
        [
            "Traceback (most recent call last):",
            '  File "/opt/jobs/dispatch.py", line 73, in process',
            "    run_step()",
            "2026-07-08 01:02:03,000 WARN retrying request later",
        ]
    )
    receipt = create_receipt(
        ledger,
        vault,
        session_id="S-1",
        tool_name="shell",
        command_or_target="python -m jobs dispatch",
        raw_output=raw_output,
        exit_code=1,
    )
    assert receipt.top_error is None


def test_receipt_top_error_generic_runtime_fatal_header(ledger, vault) -> None:
    raw_output = "\n".join(
        [
            "2026-07-08 01:02:03,000 ERROR fatal error: concurrent map writes",
            "",
            "goroutine 1 [running]:",
            "main.main()",
            "\t/srv/app/main.go:10 +0x1d",
        ]
    )
    receipt = create_receipt(
        ledger,
        vault,
        session_id="S-1",
        tool_name="shell",
        command_or_target="go run ./cmd/worker",
        raw_output=raw_output,
        exit_code=2,
    )
    assert receipt.top_error == "fatal error: concurrent map writes"


def test_format_receipt_pointer_is_compact() -> None:
    pointer = format_receipt_pointer(
        "RCPT-07",
        tool_name="shell",
        command_or_target="pytest tests/auth",
        exit_code=1,
        summary="2 failed, 14 passed",
        top_error="AssertionError@auth.py:84",
        raw_bytes=8420,
        compiled_bytes=810,
    )
    lines = pointer.split("\n")
    assert len(lines) == 3
    assert lines[0] == "[RCPT-07] shell: pytest tests/auth | exit: 1"
    assert "2 failed, 14 passed" in lines[1]
    assert "top_err: AssertionError@auth.py:84" in lines[1]
    assert lines[2] == "raw_bytes: 8420 | compiled_bytes: 810"


def test_pointer_and_stored_receipt_scrub_secret_across_ansi(
    ledger, vault
) -> None:
    split_secret = GHP[:8] + "\x1b[31m" + GHP[8:20] + "\x1b[0m" + GHP[20:]
    raw_output = "\n".join(
        [
            f"Authorization: Bearer {split_secret}",
            "AssertionError: request rejected",
            "token=" + GHP,
        ]
    )
    receipt = create_receipt(
        ledger,
        vault,
        session_id="S-1",
        tool_name="shell",
        command_or_target=f"curl -H 'Authorization: Bearer {GHP}' localhost",
        raw_output=raw_output,
        exit_code=1,
        summary=f"failed with token {GHP}",
        top_error=f"AssertionError token={GHP}",
    )
    assert GHP not in receipt.pointer
    assert "[SEC_" in receipt.pointer
    assert "\x1b[" not in receipt.pointer
    row = ledger.execute(
        "SELECT * FROM action_receipts WHERE receipt_id = ?", ("RCPT-01",)
    ).fetchone()
    for column in (
        "command_or_target",
        "summary_pointer",
        "top_error",
        "artifact_scrubbed",
    ):
        assert GHP not in row[column]
        assert "\x1b[" not in row[column]


def test_inspect_receipt_grep_and_line_limit(ledger, vault) -> None:
    raw_output = "\n".join(
        [
            f"line {i:03d} " + ("auth.py: mismatch" if i % 7 == 0 else "ok")
            for i in range(1, 501)
        ]
    )
    receipt = create_receipt(
        ledger,
        vault,
        session_id="S-1",
        tool_name="shell",
        command_or_target="pytest",
        raw_output=raw_output,
        exit_code=1,
    )

    output = inspect_receipt(
        ledger, receipt.receipt_id, vault=vault, grep="auth.py", lines=5
    )
    assert isinstance(output, ScrubbedText)
    lines = output.text.split("\n")
    assert len(lines) == 5
    assert all("auth.py: mismatch" in line for line in lines)
    assert lines[0].startswith("line 007")
    assert lines[4].startswith("line 035")

    no_match = inspect_receipt(
        ledger, receipt.receipt_id, vault=vault, grep="definitely-not-there"
    )
    assert no_match.text == ""


def test_inspect_receipt_enforces_200_line_and_10000_byte_caps(
    ledger, vault
) -> None:
    raw_output = "\n".join(f"row {i:04d} " + "x" * 40 for i in range(1, 401))
    receipt = create_receipt(
        ledger,
        vault,
        session_id="S-1",
        tool_name="shell",
        command_or_target="print rows",
        raw_output=raw_output,
    )

    capped_lines = inspect_receipt(
        ledger, receipt.receipt_id, vault=vault, lines=500
    )
    assert len(capped_lines.text.split("\n")) <= 200
    assert capped_lines.text.startswith("row 0001")
    assert "row 0200" in capped_lines.text
    assert "row 0201" not in capped_lines.text
    assert receipt.pointer  # receipt exists

    long_lines = "\n".join(f"{i:04d} " + "y" * 300 for i in range(1, 80))
    long_receipt = create_receipt(
        ledger,
        vault,
        session_id="S-1",
        tool_name="shell",
        command_or_target="print long rows",
        raw_output=long_lines,
    )
    capped_bytes = inspect_receipt(
        ledger, long_receipt.receipt_id, vault=vault, lines=200
    )
    assert len(capped_bytes.text.encode("utf-8")) <= 10_000
    assert "[truncated]" in capped_bytes.text


def test_inspect_receipt_re_scrubs_even_if_artifact_contains_raw_secret(
    ledger, vault
) -> None:
    # Defense in depth: even if a legacy row stored an unscrubbed artifact,
    # inspect_receipt must scrub the returned text again.
    token = GHP[:8] + "\x1b[31m" + GHP[8:20] + "\x1b[0m" + GHP[20:]
    db.insert_action_receipt(
        ledger,
        session_id="S-1",
        receipt_id="RCPT-99",
        epoch_number=1,
        tool_name="shell",
        command_or_target=vault.scrub("legacy command"),
        summary_pointer=vault.scrub("legacy summary"),
        raw_bytes=100,
        compiled_bytes=50,
        artifact_scrubbed=vault.scrub("legacy artifact"),
    )
    ledger.execute(
        "UPDATE action_receipts SET artifact_scrubbed = ? "
        "WHERE session_id = ? AND receipt_id = ?",
        (f"token={token}\nsecret={GHP}", "S-1", "RCPT-99"),
    )
    ledger.commit()

    output = inspect_receipt(ledger, "RCPT-99", vault=vault, lines=30)
    assert GHP not in output.text
    assert "[SEC_" in output.text
    assert "\x1b[" not in output.text


def test_inspect_receipt_missing_raises(ledger, vault) -> None:
    with pytest.raises(ReceiptNotFound):
        inspect_receipt(ledger, "RCPT-404", vault=vault)


def test_receipt_store_wrapper(ledger, vault) -> None:
    store = ReceiptStore(ledger, vault)
    receipt = store.create(
        session_id="S-1",
        tool_name="shell",
        command_or_target="echo wrapped",
        raw_output="wrapped output",
    )
    assert receipt.receipt_id == "RCPT-01"
    output = store.inspect(receipt.receipt_id, grep="wrapped")
    assert "wrapped output" in output.text


def test_parse_line_range_formats_and_strict_bounds() -> None:
    assert parse_line_range("L40-95", 200) == (40, 95)
    assert parse_line_range("40-95", 200) == (40, 95)
    assert parse_line_range("L12", 200) == (12, 12)
    assert parse_line_range(None, 10) == (1, 10)
    assert parse_line_range(None, 0) == (1, 0)
    for bad_range, total in [
        ("nonsense", 10),
        ((1, 10), 5),
        ("90-100", 50),
        ((0, 5), 10),
        ((5, 2), 10),
        ("L1-5", 0),
    ]:
        with pytest.raises(ValueError):
            parse_line_range(bad_range, total)


def _seed_file(
    conn,
    vault: LocalTokenVault,
    *,
    session_id: str = "S-1",
    file_id: str = "f04",
    canonical_path: str = "src/app.py",
    content: str,
    lane: str = "executor",
):
    scrubbed = vault.scrub(content)
    digest = "sha-" + file_id
    db.insert_file_registry(
        conn,
        session_id=session_id,
        file_id=file_id,
        canonical_path=vault.scrub(canonical_path),
    )
    db.insert_file_blob(
        conn,
        session_id=session_id,
        content_sha256=digest,
        content_scrubbed=scrubbed,
    )
    conn.execute(
        "INSERT INTO file_ledger "
        "(file_id, lane, session_id, content_sha256, zoom_level, "
        "visible_line_ranges, in_active_context, rehydrate_count, "
        "last_seen_epoch) VALUES (?, ?, ?, ?, 'L1', ?, 1, 0, 1)",
        (file_id, lane, session_id, digest, "L40-95"),
    )
    conn.commit()


def test_rehydrate_ref_returns_bounded_scrubbed_range(ledger, vault) -> None:
    content_lines = [
        f"line {i:03d} value" for i in range(1, 301)
    ]
    content_lines[49] = f"line 050 token={GHP}"
    content_lines[51] = "line 052 Authorization: Bearer " + GHP[:8] + "\x1b[31m" + GHP[8:]
    _seed_file(ledger, vault, content="\n".join(content_lines))

    output = rehydrate_ref(ledger, "f04", "L40-95", session_id="S-1", vault=vault)
    assert isinstance(output, ScrubbedText)
    lines = output.text.split("\n")
    assert len(lines) == 56
    assert lines[0] == "line 040 value"
    assert lines[-1] == "line 095 value"
    assert GHP not in output.text
    assert "\x1b[" not in output.text
    assert "[SEC_" in output.text

    first_ten = rehydrate_ref(ledger, "f04", (1, 10), session_id="S-1", vault=vault)
    assert len(first_ten.text.split("\n")) == 10
    assert first_ten.text.startswith("line 001 value")

    # Even a very wide range is capped at max_lines_raw = 200.
    wide = rehydrate_ref(ledger, "f04", "L1-300", session_id="S-1", vault=vault)
    assert len(wide.text.split("\n")) <= 200
    assert "line 201" not in wide.text

    # And bounded by max_bytes_raw = 10000.
    long_content = "\n".join(f"{i:04d} " + "z" * 300 for i in range(1, 250))
    _seed_file(
        ledger,
        vault,
        file_id="f05",
        canonical_path="src/long.py",
        content=long_content,
    )
    long_output = rehydrate_ref(ledger, "f05", "L1-200", session_id="S-1", vault=vault)
    assert len(long_output.text.encode("utf-8")) <= 10_000
    assert "[truncated]" in long_output.text

    # Explicit overrides may not raise the caps above the configured limits.
    overridden = rehydrate_ref(
        ledger,
        "f05",
        "L1-200",
        session_id="S-1",
        vault=vault,
        max_lines=999,
        max_bytes=999_999,
    )
    assert len(overridden.text.split("\n")) <= 200
    assert len(overridden.text.encode("utf-8")) <= 10_000


def test_rehydrate_ref_missing_file_raises(ledger, vault) -> None:
    with pytest.raises(FileRefNotFound):
        rehydrate_ref(ledger, "missing", "L1-10", session_id="S-1", vault=vault)


def test_rehydrate_ref_rejects_invalid_ranges_and_empty_file(ledger, vault) -> None:
    _seed_file(
        ledger,
        vault,
        content="\n".join(f"line {i:03d}" for i in range(1, 31)),
    )
    for bad_range in (
        "L0-5",
        "L10-5",
        "L31",
        "L1-99",
        (1, 31),
        (0, 5),
        "nonsense",
        "",
    ):
        with pytest.raises(ValueError):
            rehydrate_ref(
                ledger,
                "f04",
                bad_range,
                session_id="S-1",
                vault=vault,
            )
    row = ledger.execute(
        "SELECT rehydrate_count FROM file_ledger WHERE file_id = 'f04'"
    ).fetchone()
    assert row["rehydrate_count"] == 0

    # A valid single-line index, en-dash range, and whole-file default work.
    assert rehydrate_ref(ledger, "f04", "L30", session_id="S-1", vault=vault).text == "line 030"
    assert (
        rehydrate_ref(ledger, "f04", "L1–2", session_id="S-1", vault=vault).text
        == "line 001\nline 002"
    )
    whole = rehydrate_ref(ledger, "f04", None, session_id="S-1", vault=vault)
    assert len(whole.text.split("\n")) == 30

    _seed_file(
        ledger,
        vault,
        file_id="f06",
        canonical_path="src/empty.py",
        content="",
    )
    with pytest.raises(ValueError):
        rehydrate_ref(ledger, "f06", "L1", session_id="S-1", vault=vault)
    assert rehydrate_ref(ledger, "f06", None, session_id="S-1", vault=vault).text == ""


def test_limits_from_config_defaults(monkeypatch) -> None:
    monkeypatch.setattr(receipts, "load_config", lambda: {})
    assert receipts._limits_from_config(None) == (200, 10_000, 3)
    custom = {"tool_output": {"max_lines_raw": 50, "max_bytes_raw": 500, "receipt_preview_lines": 2}}
    assert receipts._limits_from_config(custom) == (50, 500, 2)
