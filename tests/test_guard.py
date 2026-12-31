"""Tests for the FR-11 guard: budgets, daily cap, loop guard, context fence."""

from __future__ import annotations

import sqlite3
from datetime import date
from pathlib import Path

import pytest

from delta_harness.config import load_config
from delta_harness.guard import (
    BudgetGuard,
    ContextFenceExceeded,
    DailyBudgetExceeded,
    GuardViolation,
    LoopGuard,
    RepeatedErrorLoop,
    TokenBudgetExceeded,
    TurnLimitExceeded,
    normalize_error,
    usage_budget_units,
    weighted_tokens,
)
from delta_harness.ledger import db
from delta_harness.router import UsageMetrics

CONFIG_PATH = Path(__file__).resolve().parent / "fixtures" / "harness.config.json"


def make_config() -> dict:
    cfg = load_config(CONFIG_PATH)
    cfg.setdefault("runtime", {})["global_usage_db"] = None
    return cfg


def make_usage_db(path: Path) -> Path:
    db.init_global_usage_db(path)
    return path


def insert_usage(
    path: Path,
    *,
    request_id: str,
    input_tokens: int | None,
    cached_tokens: int | None = 0,
    cache_write_tokens: int | None = 0,
    output_tokens: int | None,
    usage_status: str = "exact",
    source: str = "delta_harness",
    recorded_date: str | None = None,
) -> None:
    conn = db.connect(path)
    try:
        db.insert_usage_event(
            conn,
            request_id=request_id,
            project_hash="p",
            session_id="s",
            execution_mode="coding",
            agent_tier="executor",
            provider="kenari",
            model_id="kenari/test-executor",
            source=source,
            input_tokens=input_tokens,
            cached_tokens=cached_tokens,
            cache_write_tokens=cache_write_tokens,
            output_tokens=output_tokens,
            usage_status=usage_status,
            recorded_date=recorded_date or date.today().isoformat(),
        )
        conn.commit()
    finally:
        conn.close()


# --- Limits from harness.config.json ----------------------------------------


def test_limits_come_from_config() -> None:
    cfg = make_config()
    guard = BudgetGuard(cfg)
    assert guard.max_turns_per_task == 30
    assert guard.max_tokens_per_task == 500_000
    assert guard.max_same_error == 3
    assert guard.max_tokens_per_day == 2_000_000
    assert guard.context_limit == 120_000
    assert guard.output_limit == 16_000
    assert guard.safety_margin_tokens == 4_000
    assert guard.context_fence == 100_000


def test_limits_fall_back_to_defaults() -> None:
    guard = BudgetGuard({})
    assert guard.max_turns_per_task == 30
    assert guard.max_tokens_per_task == 500_000
    assert guard.max_same_error == 3
    assert guard.max_tokens_per_day == 2_000_000
    assert guard.context_fence_tokens() == 100_000


# --- Weighted budget units ---------------------------------------------------


def test_weighted_tokens_formula() -> None:
    # T_miss=600, T_hit=400 -> 600 + 0.25*400 = 700, + output 100 = 800
    assert weighted_tokens(1000, 400, 0, 100) == 800.0
    assert weighted_tokens(1000, 0, 0, 100) == 1100.0
    # cache_write is not a hit; it is excluded from T_miss and weighted 0
    assert weighted_tokens(1000, 100, 200, 50) == 700 + 25 + 50


def test_usage_budget_units_exact_and_unknown() -> None:
    exact = UsageMetrics(
        input_tokens=1000,
        cached_tokens=400,
        cache_write_tokens=0,
        output_tokens=100,
        t_miss=600,
        usage_status="exact",
    )
    assert usage_budget_units(exact) == 800.0
    assert usage_budget_units(exact) == (
        600 + 0.25 * 400 + 100
    )
    unknown = UsageMetrics(usage_status="unknown")
    assert usage_budget_units(unknown) is None
    failed = UsageMetrics(usage_status="failed")
    assert usage_budget_units(failed) is None
    # Mapping input is supported too
    assert (
        usage_budget_units(
            {"usage_status": "exact", "input_tokens": 1000, "cached_tokens": 400, "output_tokens": 100}
        )
        == 800.0
    )


def test_add_usage_accounts_exact_and_unknown_separately(tmp_path: Path) -> None:
    usage_db = make_usage_db(tmp_path / "global_usage.db")
    guard = BudgetGuard(make_config(), usage_db_path=usage_db)
    guard.reset_task("T-1")

    exact = UsageMetrics(
        input_tokens=1000,
        cached_tokens=400,
        output_tokens=100,
        t_miss=600,
        usage_status="exact",
    )
    assert guard.add_usage(exact) == 800.0
    assert guard.task_budget_used == 800.0
    assert guard.session_budget_used == 800.0
    assert guard.unknown_requests == 0

    # Unknown usage must not be counted as zero silently: tracked, estimated
    # conservatively, and never written into llm_usage_events by the guard.
    unknown = UsageMetrics(usage_status="unknown")
    assert guard.add_usage(unknown, estimate_tokens=1200) is None
    assert guard.unknown_requests == 1
    assert guard.estimated_unknown_tokens == 1200
    assert guard.task_budget_used == 800.0 + 1200.0
    assert guard.session_budget_used == 800.0 + 1200.0

    # Failed requests are tracked separately and do not consume budget.
    assert guard.add_usage(UsageMetrics(usage_status="failed")) is None
    assert guard.failed_requests == 1
    assert guard.unknown_requests == 1

    conn = sqlite3.connect(usage_db)
    try:
        count = conn.execute("SELECT COUNT(*) FROM llm_usage_events").fetchone()[0]
    finally:
        conn.close()
    assert count == 0


def test_add_usage_accepts_chat_result_like_objects() -> None:
    class Result:
        def __init__(self, usage: UsageMetrics) -> None:
            self.usage = usage

    guard = BudgetGuard(make_config())
    guard.reset_task("T-2")
    result = Result(
        UsageMetrics(
            input_tokens=2000,
            cached_tokens=1000,
            output_tokens=500,
            t_miss=1000,
            usage_status="exact",
        )
    )
    assert guard.add_usage(result) == 1000 + 250 + 500


def test_unknown_usage_still_enforces_task_budget() -> None:
    guard = BudgetGuard(make_config())
    guard.reset_task("T-3")
    guard.add_usage(UsageMetrics(usage_status="unknown"), estimate_tokens=10)
    assert guard.unknown_requests == 1
    with pytest.raises(TokenBudgetExceeded) as excinfo:
        guard.add_usage(UsageMetrics(usage_status="unknown"), estimate_tokens=500_000)
    assert excinfo.value.reason == "max_tokens_per_task"
    assert excinfo.value.limit == 500_000
    assert excinfo.value.current >= 500_000


# --- Task budget & turns -----------------------------------------------------


def test_task_token_budget_stops_at_limit() -> None:
    guard = BudgetGuard(make_config())
    guard.reset_task("T-4")
    usage = UsageMetrics(
        input_tokens=250_000, cached_tokens=0, output_tokens=0, t_miss=250_000, usage_status="exact"
    )
    guard.add_usage(usage)
    assert guard.task_budget_used == 250_000
    with pytest.raises(TokenBudgetExceeded) as excinfo:
        guard.add_usage(usage)
    assert excinfo.value.reason == "max_tokens_per_task"
    assert excinfo.value.limit == 500_000
    assert excinfo.value.current == 500_000


def test_turn_limit_30_and_reset_per_task() -> None:
    guard = BudgetGuard(make_config())
    guard.reset_task("T-5")
    for index in range(30):
        assert guard.start_turn() == index + 1
    with pytest.raises(TurnLimitExceeded) as excinfo:
        guard.start_turn()
    assert excinfo.value.reason == "max_turns_per_task"
    assert excinfo.value.limit == 30
    assert excinfo.value.current == 30
    assert guard.turns_used == 30

    guard.reset_task("T-6")
    assert guard.turns_used == 0
    assert guard.task_budget_used == 0.0
    assert guard.start_turn() == 1


# --- Daily cap from global_usage.db ----------------------------------------


def test_daily_tokens_aggregates_today_from_global_usage_db(tmp_path: Path) -> None:
    usage_db = make_usage_db(tmp_path / "global_usage.db")
    today = date.today().isoformat()
    other_day = "1999-01-01"
    # 1000 input (400 cached -> 600 miss) + 0.25*400 + output 100 = 800
    insert_usage(
        usage_db,
        request_id="r1",
        input_tokens=1000,
        cached_tokens=400,
        output_tokens=100,
        recorded_date=today,
    )
    # Ignored: other date.
    insert_usage(
        usage_db,
        request_id="r2",
        input_tokens=9_000_000,
        cached_tokens=0,
        output_tokens=9_000_000,
        recorded_date=other_day,
    )
    # Ignored: not delta_harness source.
    insert_usage(
        usage_db,
        request_id="r3",
        input_tokens=9_000_000,
        cached_tokens=0,
        output_tokens=9_000_000,
        source="9router",
        recorded_date=today,
    )
    # Ignored: unknown/failed rows have NULL tokens and no weighted total.
    insert_usage(
        usage_db,
        request_id="r4",
        input_tokens=None,
        cached_tokens=None,
        output_tokens=None,
        usage_status="unknown",
        recorded_date=today,
    )
    insert_usage(
        usage_db,
        request_id="r5",
        input_tokens=None,
        cached_tokens=None,
        output_tokens=None,
        usage_status="failed",
        recorded_date=today,
    )

    guard = BudgetGuard(make_config(), usage_db_path=usage_db)
    assert guard.daily_tokens_used() == 800.0
    assert guard.check_daily() == 800.0


def test_daily_budget_exceeded_stops_request(tmp_path: Path) -> None:
    usage_db = make_usage_db(tmp_path / "global_usage.db")
    insert_usage(
        usage_db,
        request_id="big",
        input_tokens=1_500_000,
        cached_tokens=0,
        output_tokens=500_000,
    )
    guard = BudgetGuard(make_config(), usage_db_path=usage_db)
    with pytest.raises(DailyBudgetExceeded) as excinfo:
        guard.check_daily()
    assert excinfo.value.reason == "max_tokens_per_day"
    assert excinfo.value.limit == 2_000_000
    assert excinfo.value.current == 2_000_000.0
    with pytest.raises(DailyBudgetExceeded):
        guard.before_request()


def test_daily_used_is_zero_when_db_missing_or_empty(tmp_path: Path) -> None:
    missing = BudgetGuard(
        make_config(), usage_db_path=tmp_path / "missing" / "global_usage.db"
    )
    assert missing.daily_tokens_used() == 0.0
    empty_db = make_usage_db(tmp_path / "empty.db")
    guard = BudgetGuard(make_config(), usage_db_path=empty_db)
    assert guard.daily_tokens_used() == 0.0


# --- Loop guard / error normalization --------------------------------------


def test_normalize_error_strips_volatile_details() -> None:
    first = (
        "2026-12-22T10:11:12.123Z Error at src/app.py:42:7 in L42 "
        "pid=1234 handler 0x7ffde000 line 99 failed request "
        "550e8400-e29b-41d4-a716-446655440000"
    )
    second = (
        "2026-12-23 01:02:03 Error at src/app.py:77:1 in L88 "
        "pid=9999 handler 0xdeadbeef line 12 failed request "
        "11111111-2222-3333-4444-555555555555"
    )
    assert normalize_error(first) == normalize_error(second)
    assert "<ts>" in normalize_error(first)
    assert "42" not in normalize_error(first)
    assert "1234" not in normalize_error(first)
    assert "0x7ffde000" not in normalize_error(first)
    assert normalize_error(first) != normalize_error("ImportError: module not found")


def test_loop_guard_stops_on_third_identical_error() -> None:
    guard = LoopGuard(max_same_error=3)
    variants = [
        "2026-12-22T10:00:01Z tests/test_a.py:10 AssertionError pid=100 0xAAA",
        "2026-12-22T10:00:02Z tests/test_a.py:20 AssertionError pid=200 0xBBB",
        "2026-12-22T10:00:03Z tests/test_a.py:30 AssertionError pid=300 0xCCC",
    ]
    assert guard.check(variants[0]) == 1
    assert guard.check(variants[1]) == 2
    with pytest.raises(RepeatedErrorLoop) as excinfo:
        guard.check(variants[2])
    assert excinfo.value.reason == "loop_guard"
    assert excinfo.value.limit == 3
    assert excinfo.value.current == 3
    assert isinstance(excinfo.value, GuardViolation)
    assert excinfo.value.count == 3


def test_loop_guard_distinct_errors_do_not_trip() -> None:
    guard = LoopGuard(max_same_error=3)
    assert guard.check("ValueError: bad input") == 1
    assert guard.check("TimeoutError: gateway timeout") == 1
    assert guard.check("ValueError: bad input") == 2
    assert guard.check("TimeoutError: gateway timeout") == 2
    assert guard.count_for("ValueError: bad input") == 2
    with pytest.raises(RepeatedErrorLoop):
        guard.check("TimeoutError: gateway timeout")


def test_loop_guard_reset_and_acknowledge() -> None:
    guard = LoopGuard(max_same_error=3)
    guard.check("same")
    guard.check("same")
    guard.acknowledge("same")
    assert guard.count_for("same") == 0
    assert guard.check("same") == 1
    guard.check("same")
    guard.reset()
    assert guard.count_for("same") == 0
    assert guard.max_count == 0


def test_budget_guard_delegates_loop_guard() -> None:
    guard = BudgetGuard(make_config())
    guard.reset_task("T-7")
    guard.check_error("error at line 1")
    guard.check_error("error at line 2")
    with pytest.raises(RepeatedErrorLoop):
        guard.check_error("error at line 3")
    guard.reset_task("T-8")
    assert guard.record_error("anything") == 1


# --- Context fence -----------------------------------------------------------


def test_context_fence_math() -> None:
    guard = BudgetGuard(make_config())
    assert guard.context_fence == 120_000 - 16_000 - 4_000 == 100_000
    guard.check_context(100_000)
    with pytest.raises(ContextFenceExceeded) as excinfo:
        guard.check_context(100_001)
    assert excinfo.value.reason == "context_fence"
    assert excinfo.value.limit == 100_000
    assert excinfo.value.current == 100_001
    message = str(excinfo.value).lower()
    assert "context fence" in message
    assert "199" not in message  # no silent truncation promise; explicit stop
    assert "blocked" in message or "stop" in message or "dihentikan" in message


def test_before_request_stops_before_sending_over_fence() -> None:
    guard = BudgetGuard(make_config())
    guard.reset_task("T-9")
    guard.before_request(estimated_tokens=99_999)
    assert guard.turns_used == 0
    with pytest.raises(ContextFenceExceeded):
        guard.before_request(estimated_tokens=100_001)
    assert guard.turns_used == 0  # blocked before consuming a turn


def test_before_request_checks_turn_budget_first() -> None:
    guard = BudgetGuard(make_config())
    guard.reset_task("T-10")
    guard.turns_used = 30
    with pytest.raises(TurnLimitExceeded):
        guard.before_request(estimated_tokens=1)


def test_normalize_error_normalizes_secret_placeholder_ids() -> None:
    first = normalize_error("tool failed with token [SEC_1] missing")
    second = normalize_error("tool failed with token [SEC_42] missing")
    third = normalize_error("tool failed with token [SEC_999] missing")
    assert first == second == third
    assert "[sec_1]" not in first
    assert "[sec_42]" not in second

    guard = LoopGuard(max_same_error=3)
    assert guard.check("error referencing [SEC_1]") == 1
    assert guard.check("error referencing [SEC_2]") == 2
    with pytest.raises(RepeatedErrorLoop):
        guard.check("error referencing [SEC_123]")
