"""FR-14: usage report ranges, cost estimates and CSV export."""

from __future__ import annotations

import csv
import io
from datetime import date, timedelta
from pathlib import Path

import pytest
from typer.testing import CliRunner

from delta_harness import usage as usage_mod
from delta_harness.cli import app
from delta_harness.compiler.vault import LocalTokenVault
from delta_harness.config import load_config
from delta_harness.ledger import db
from delta_harness.cli import run_session

CONFIG_PATH = Path(__file__).resolve().parent / "fixtures" / "harness.config.json"
TODAY = date(2026, 12, 24)
GHP = "ghp_" + "A1b2C3d4E5f6G7h8I9j0K1l2M3n4O5p6Q7r8"
CSV_COLUMNS = [
    "date",
    "source",
    "provider",
    "model",
    "agent_tier",
    "requests",
    "input_tokens",
    "cached_tokens",
    "output_tokens",
    "cost_usd",
    "cost_idr",
    "usd_idr_rate",
    "rate_date",
    "usage_status",
]


def make_db(tmp_path: Path) -> Path:
    path = tmp_path / "global_usage.db"
    db.init_global_usage_db(path)
    return path


def add_event(
    conn,
    request_id: str,
    *,
    day: date,
    source: str = "delta_harness",
    tier: str = "executor",
    provider: str = "kenari",
    model: str = "kenari/test-executor",
    input_tokens: int | None = 1000,
    cached_tokens: int | None = 400,
    cache_write_tokens: int | None = 0,
    output_tokens: int | None = 100,
    cost_usd_est: float | None = None,
    status: str = "exact",
) -> None:
    db.insert_usage_event(
        conn,
        request_id=request_id,
        project_hash="project",
        session_id="S-usage",
        execution_mode="coding",
        agent_tier=tier,
        provider=provider,
        model_id=model,
        source=source,
        input_tokens=input_tokens,
        cached_tokens=cached_tokens,
        cache_write_tokens=cache_write_tokens,
        output_tokens=output_tokens,
        cost_usd_est=cost_usd_est,
        usage_status=status,
        recorded_date=day.isoformat(),
    )


def raw_totals(conn, start: date, end: date) -> tuple[int, int, int, int]:
    row = conn.execute(
        "SELECT COUNT(*), "
        "COALESCE(SUM(input_tokens), 0), "
        "COALESCE(SUM(cached_tokens), 0), "
        "COALESCE(SUM(output_tokens), 0) "
        "FROM llm_usage_events "
        "WHERE source = 'delta_harness' AND recorded_date BETWEEN ? AND ?",
        (start.isoformat(), end.isoformat()),
    ).fetchone()
    return (int(row[0]), int(row[1]), int(row[2]), int(row[3]))


def test_usage_report_totals_match_raw_telemetry_for_supported_ranges(
    tmp_path: Path,
) -> None:
    path = make_db(tmp_path)
    conn = db.connect(path)
    try:
        offsets = [0, 0, 1, 6, 7, 13, 14, 29, 30, 31]
        for index, offset in enumerate(offsets):
            add_event(
                conn,
                f"req-{index}",
                day=TODAY - timedelta(days=offset),
                input_tokens=1000 + index,
                cached_tokens=400 + index,
                output_tokens=100 + index,
            )
        # Another source must never be added to DeltaHarness totals.
        add_event(
            conn,
            "req-9router",
            day=TODAY,
            source="9router",
            input_tokens=999_999,
            cached_tokens=999_999,
            output_tokens=999_999,
        )
        conn.commit()

        for days in (1, 7, 14, 30):
            report = usage_mod.build_usage_report(
                conn, days=days, today=TODAY, config=None
            )
            start = TODAY - timedelta(days=days - 1)
            expected = raw_totals(conn, start, TODAY)
            assert report.days == days
            assert report.start_date == start.isoformat()
            assert report.end_date == TODAY.isoformat()
            assert (
                report.totals.requests,
                report.totals.input_tokens,
                report.totals.cached_tokens,
                report.totals.output_tokens,
            ) == expected
            assert all(row.source == "delta_harness" for row in report.rows)
    finally:
        conn.close()

    with pytest.raises(ValueError):
        usage_mod.build_usage_report(conn, days=2, today=TODAY)


def test_usage_csv_has_required_columns_costs_and_rate(tmp_path: Path) -> None:
    path = make_db(tmp_path)
    conn = db.connect(path)
    try:
        add_event(conn, "req-a", day=TODAY, tier="planner")
        add_event(
            conn,
            "req-b",
            day=TODAY,
            tier="worker_free",
            provider="oc",
            model="oc/muse-ember-1.1-free",
            input_tokens=200,
            cached_tokens=0,
            output_tokens=20,
            cost_usd_est=0.01,
        )
        db.upsert_exchange_rate(
            conn, rate_date=TODAY.isoformat(), usd_to_idr=16_000.0
        )
        conn.commit()
        report = usage_mod.build_usage_report(
            conn, days=1, today=TODAY, config=load_config(CONFIG_PATH)
        )
    finally:
        conn.close()

    text = usage_mod.format_usage_csv(report)
    reader = csv.DictReader(io.StringIO(text))
    assert reader.fieldnames == CSV_COLUMNS
    rows = list(reader)
    assert {row["agent_tier"] for row in rows} == {"planner", "worker_free"}
    executor = next(row for row in rows if row["agent_tier"] == "planner")
    assert executor["date"] == TODAY.isoformat()
    assert executor["source"] == "delta_harness"
    assert executor["provider"] == "kenari"
    assert executor["model"] == "kenari/test-executor"
    assert executor["requests"] == "1"
    assert executor["input_tokens"] == "1000"
    assert executor["cached_tokens"] == "400"
    assert executor["output_tokens"] == "100"
    # 600 miss * 1500 + 400 hit * 50 + 100 output * 5500 = 1.47 IDR
    assert float(executor["cost_idr"]) == pytest.approx(1.47)
    assert float(executor["cost_usd"]) == pytest.approx(1.47 / 16_000)
    assert float(executor["usd_idr_rate"]) == pytest.approx(16_000)
    assert executor["rate_date"] == TODAY.isoformat()

    worker = next(row for row in rows if row["agent_tier"] == "worker_free")
    assert float(worker["cost_usd"]) == pytest.approx(0.01)
    assert float(worker["cost_idr"]) == pytest.approx(160.0)
    assert worker["usd_idr_rate"] == "16000.000000"


def test_usage_report_does_not_double_count_sources(tmp_path: Path) -> None:
    path = make_db(tmp_path)
    conn = db.connect(path)
    try:
        add_event(conn, "same-request", day=TODAY, input_tokens=1000)
        add_event(
            conn,
            "same-request",
            day=TODAY,
            source="9router",
            input_tokens=5000,
            cached_tokens=0,
            output_tokens=500,
        )
        conn.commit()
        report = usage_mod.build_usage_report(conn, days=1, today=TODAY)
    finally:
        conn.close()
    assert report.totals.requests == 1
    assert report.totals.input_tokens == 1000
    assert report.totals.output_tokens == 100


def test_exchange_rate_helpers_use_latest_rate_on_or_before_date(
    tmp_path: Path,
) -> None:
    path = make_db(tmp_path)
    conn = db.connect(path)
    try:
        db.upsert_exchange_rate(conn, rate_date="2026-12-20", usd_to_idr=15_000)
        db.upsert_exchange_rate(conn, rate_date="2026-12-23", usd_to_idr=16_000)
        db.upsert_exchange_rate(conn, rate_date="2026-12-23", usd_to_idr=16_500)
        conn.commit()
        assert db.get_exchange_rate(conn, "2026-12-19") is None
        rate = db.get_exchange_rate(conn, "2026-12-24")
        assert rate is not None
        assert rate["rate_date"] == "2026-12-23"
        assert rate["usd_to_idr"] == 16_500
    finally:
        conn.close()


def test_usage_report_redacts_secrets_in_rendered_output(tmp_path: Path) -> None:
    path = make_db(tmp_path)
    conn = db.connect(path)
    try:
        add_event(conn, "req-secret", day=TODAY, model=f"model-{GHP}")
        db.upsert_exchange_rate(conn, rate_date=TODAY.isoformat(), usd_to_idr=16_000)
        conn.commit()
        report = usage_mod.build_usage_report(conn, days=1, today=TODAY)
    finally:
        conn.close()
    vault = LocalTokenVault()
    rendered = usage_mod.format_usage_report(report, vault=vault)
    csv_text = usage_mod.format_usage_csv(report, vault=vault)
    assert GHP not in rendered
    assert GHP not in csv_text
    assert "[SEC_" in rendered
    assert "[SEC_" in csv_text
    assert "estimasi" in rendered


def test_usage_cli_writes_csv_and_records_rate(tmp_path: Path) -> None:
    path = make_db(tmp_path)
    conn = db.connect(path)
    try:
        add_event(conn, "req-cli", day=TODAY, model=f"model-{GHP}")
        conn.commit()
    finally:
        conn.close()

    out_path = tmp_path / "usage.csv"
    runner = CliRunner()
    result = runner.invoke(
        app,
        [
            "usage",
            "--config",
            str(CONFIG_PATH),
            "--usage-db",
            str(path),
            "--days",
            "1",
            "--today",
            TODAY.isoformat(),
            "--rate",
            "16000",
            "--csv",
            "--output",
            str(out_path),
        ],
    )
    assert result.exit_code == 0, result.output
    assert out_path.is_file()
    text = out_path.read_text(encoding="utf-8")
    assert GHP not in text
    reader = csv.DictReader(io.StringIO(text))
    assert reader.fieldnames == CSV_COLUMNS
    rows = list(reader)
    assert rows[0]["rate_date"] == TODAY.isoformat()
    assert float(rows[0]["usd_idr_rate"]) == pytest.approx(16_000)

    conn = db.connect(path)
    try:
        rate = db.get_exchange_rate(conn, TODAY.isoformat())
        assert rate is not None
        assert rate["usd_to_idr"] == 16_000
    finally:
        conn.close()

    table = runner.invoke(
        app,
        [
            "usage",
            "--config",
            str(CONFIG_PATH),
            "--usage-db",
            str(path),
            "--days",
            "7",
            "--today",
            TODAY.isoformat(),
        ],
    )
    assert table.exit_code == 0, table.output
    assert "Usage 7 hari" in table.output
    assert "Total:" in table.output
    assert "estimasi" in table.output

    invalid = runner.invoke(
        app,
        [
            "usage",
            "--config",
            str(CONFIG_PATH),
            "--usage-db",
            str(path),
            "--days",
            "2",
        ],
    )
    assert invalid.exit_code == 1
    assert "1, 7, 14, 30" in invalid.output


def test_interactive_usage_slash_command_prints_report_without_llm(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = make_db(tmp_path)
    conn = db.connect(path)
    try:
        add_event(conn, "req-slash", day=TODAY)
        db.upsert_exchange_rate(conn, rate_date=TODAY.isoformat(), usd_to_idr=16_000)
        conn.commit()
    finally:
        conn.close()

    class NoChatClient:
        async def chat(self, **kwargs):  # pragma: no cover - must not be called
            raise AssertionError("usage slash command must not call the LLM")

    inputs = iter(["/usage 7", "/exit"])
    monkeypatch.setattr("builtins.input", lambda prompt="": next(inputs))
    from io import StringIO

    from rich.console import Console

    stream = StringIO()
    console = Console(
        file=stream, width=220, force_terminal=False, color_system=None
    )
    code, output = run_session(
        config_path=CONFIG_PATH,
        workspace=tmp_path / "ws",
        client=NoChatClient(),
        console=console,
        session_id="S-slash-usage",
        ledger_path=tmp_path / "ledger.db",
        usage_db_path=path,
    )
    assert code == 0
    assert output == ""
    rendered = stream.getvalue()
    assert "Usage 7 hari" in rendered
    assert "Total:" in rendered
    assert "estimasi" in rendered


def test_usage_report_source_header_and_dict(tmp_path: Path) -> None:
    path = make_db(tmp_path)
    conn = db.connect(path)
    try:
        add_event(conn, "req-delta", day=TODAY, source="delta_harness")
        add_event(
            conn,
            "req-9router",
            day=TODAY,
            source="9router",
            input_tokens=5000,
            cached_tokens=0,
            output_tokens=500,
        )
        conn.commit()
        report = usage_mod.build_usage_report(
            conn, days=1, today=TODAY, source="9router"
        )
    finally:
        conn.close()
    assert report.source == "9router"
    assert report.to_dict()["source"] == "9router"
    assert report.totals.requests == 1
    assert report.totals.input_tokens == 5000
    rendered = usage_mod.format_usage_report(report)
    assert "sumber: 9router" in rendered
    assert "sumber: delta_harness" not in rendered


def test_pricing_rejects_null_and_invalid_values(tmp_path: Path) -> None:
    config = load_config(CONFIG_PATH)
    config["models"]["executor"]["price_hit_per_1m"] = None
    assert (
        usage_mod.pricing_from_config(config, "kenari/test-executor")
        is None
    )
    config["models"]["executor"]["price_hit_per_1m"] = 95
    config["models"]["executor"]["price_out_per_1m"] = "not-a-number"
    assert (
        usage_mod.pricing_from_config(config, "kenari/test-executor")
        is None
    )

    path = make_db(tmp_path)
    conn = db.connect(path)
    try:
        add_event(conn, "req-pricing", day=TODAY)
        db.insert_model_pricing(
            conn,
            model_id="kenari/test-executor",
            provider="kenari",
            price_miss_per_1m=1500,
            price_hit_per_1m=50,  # type: ignore[arg-type]
            price_write_per_1m=0,
            price_out_per_1m="bad",  # type: ignore[arg-type]
            effective_from="2026-01-01",
        )
        db.upsert_exchange_rate(
            conn, rate_date=TODAY.isoformat(), usd_to_idr=16_000
        )
        conn.execute(
            "UPDATE exchange_rates SET usd_to_idr = ? WHERE rate_date = ?",
            ("bad", TODAY.isoformat()),
        )
        conn.commit()
        report = usage_mod.build_usage_report(
            conn, days=1, today=TODAY, config=None
        )
    finally:
        conn.close()
    assert report.totals.requests == 1
    assert report.totals.cost_usd is None
    assert report.totals.cost_idr is None
    assert report.rows[0].usd_idr_rate is None


def test_usage_report_keeps_known_cost_when_mixed_with_unknown(
    tmp_path: Path,
) -> None:
    path = make_db(tmp_path)
    conn = db.connect(path)
    try:
        add_event(conn, "req-known", day=TODAY, cost_usd_est=0.01)
        add_event(conn, "req-unknown", day=TODAY, cost_usd_est=None)
        db.upsert_exchange_rate(
            conn, rate_date=TODAY.isoformat(), usd_to_idr=16_000
        )
        conn.commit()
        report = usage_mod.build_usage_report(
            conn, days=1, today=TODAY, config=None
        )
    finally:
        conn.close()
    assert len(report.rows) == 1
    assert report.rows[0].requests == 2
    assert report.rows[0].cost_usd == pytest.approx(0.01)
    assert report.rows[0].cost_idr == pytest.approx(160.0)
    assert report.totals.cost_usd == pytest.approx(0.01)
    assert report.totals.cost_idr == pytest.approx(160.0)


def test_usage_formatters_redact_without_explicit_vault(tmp_path: Path) -> None:
    path = make_db(tmp_path)
    conn = db.connect(path)
    try:
        add_event(conn, "req-secret", day=TODAY, model=f"model-{GHP}")
        db.upsert_exchange_rate(
            conn, rate_date=TODAY.isoformat(), usd_to_idr=16_000
        )
        conn.commit()
        report = usage_mod.build_usage_report(conn, days=1, today=TODAY)
    finally:
        conn.close()

    rendered = usage_mod.format_usage_report(report)
    csv_text = usage_mod.format_usage_csv(report)
    assert GHP not in rendered
    assert GHP not in csv_text
    assert "[SEC_" in rendered
    assert "[SEC_" in csv_text
    reader = csv.DictReader(io.StringIO(csv_text))
    assert reader.fieldnames == CSV_COLUMNS
    assert len(list(reader)) == 1

