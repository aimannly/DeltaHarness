"""Real fixture repositories, prompts, and pytest runner for Task 11.

Each of the three benchmark scenarios lives in its own isolated temporary
repository with an actual ``tests/`` suite.  The runner executes ``pytest`` in
the repository to obtain the task pass rate from real test results (not from
fixture placeholders).  The on-disk templates are created programmatically so
the project's own pytest collection never picks them up.
"""

from __future__ import annotations

import re
import subprocess
import sys
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from delta_harness.procenv import clean_env

SCENARIOS: tuple[str, ...] = ("A", "B", "C")
SCENARIO_TITLES: dict[str, str] = {
    "A": "Bug fix satu file",
    "B": "Refactor lintas file",
    "C": "Debugging log besar",
}


@dataclass(frozen=True)
class ScenarioSpec:
    scenario: str
    title: str
    prompt: str
    expected_tests: int
    files: Mapping[str, str]
    solution_files: Mapping[str, str]
    log_lines: int = 0


@dataclass(frozen=True)
class TestOutcome:
    executed: bool
    returncode: int | None
    tests_total: int
    tests_passed: int
    tests_failed: int
    task_passed: bool
    test_pass_rate: float
    duration_ms: int = 0
    output_tail: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "executed": self.executed,
            "returncode": self.returncode,
            "tests_total": self.tests_total,
            "tests_passed": self.tests_passed,
            "tests_failed": self.tests_failed,
            "task_passed": self.task_passed,
            "test_pass_rate": self.test_pass_rate,
            "duration_ms": self.duration_ms,
            "output_tail": self.output_tail,
        }


def _build_large_failure_log() -> str:
    lines: list[str] = []
    for index in range(560):
        minute = (index // 60) % 60
        second = index % 60
        timestamp = f"2026-12-20T10:{minute:02d}:{second:02d}.123Z"
        if index % 3 == 0:
            lines.append(
                f"{timestamp} WARNING retryable timeout calling inventory "
                f"service (attempt {(index % 5) + 1}/5)"
            )
        else:
            lines.append(
                f"{timestamp} DEBUG lookup=stock:SKU-{(index % 7) + 1} "
                "cache_miss source=fixture"
            )
    lines.extend(
        [
            "2026-12-20T10:00:59.500Z ERROR pytest run failed",
            "Traceback (most recent call last):",
            '  File "...site-packages/_pytest/python.py", line 166, in testfunction',
            "    testfunction(**testargs)",
            '  File "tests/test_inventory.py", line 10, in '
            "test_reserve_exact_available_stock",
            '    assert reserve_stock({"SKU-1": 5}, "SKU-1", 5) == {"SKU-1": 0}',
            '  File "app/inventory.py", line 14, in reserve_stock',
            '    raise InsufficientStock(f"insufficient stock for {sku}")',
            "app.inventory.InsufficientStock: insufficient stock for SKU-1",
            "=========================== short test summary info ===========================",
            "FAILED tests/test_inventory.py::test_reserve_exact_available_stock",
            "1 failed, 2 passed in 0.04s",
        ]
    )
    return "\n".join(lines) + "\n"


_PRICING_BUGGY = '''"""Pricing helpers for the dummy shop."""


def apply_discount(price_cents: int, percent: int) -> int:
    """Return the price after a percentage discount, rounded half up."""
    if price_cents < 0:
        raise ValueError("price_cents must be non-negative")
    if not 0 <= percent <= 100:
        raise ValueError("percent must be between 0 and 100")
    discount = (price_cents * percent) // 100
    return price_cents - discount
'''

_PRICING_FIXED = '''"""Pricing helpers for the dummy shop."""


def apply_discount(price_cents: int, percent: int) -> int:
    """Return the price after a percentage discount, rounded half up."""
    if price_cents < 0:
        raise ValueError("price_cents must be non-negative")
    if not 0 <= percent <= 100:
        raise ValueError("percent must be between 0 and 100")
    discount = (price_cents * percent + 50) // 100
    return price_cents - discount
'''

_TEST_PRICING = '''from app.pricing import apply_discount


def _raises_value_error(fn):
    try:
        fn()
    except ValueError:
        return True
    return False


def test_discount_rounds_half_up():
    assert apply_discount(1050, 15) == 892
    assert apply_discount(1, 50) == 0
    assert apply_discount(99, 50) == 49


def test_discount_edges():
    assert apply_discount(999, 0) == 999
    assert apply_discount(999, 100) == 0
    assert apply_discount(1000, 10) == 900


def test_discount_validation():
    assert _raises_value_error(lambda: apply_discount(-1, 10))
    assert _raises_value_error(lambda: apply_discount(100, 101))
    assert _raises_value_error(lambda: apply_discount(100, -1))
'''

_SHOP_FORMATTING_OLD = '''"""Money formatting helpers."""


def format_money(amount_cents: int) -> str:
    return f"${amount_cents / 100:.2f}"
'''

_SHOP_FORMATTING_NEW = '''"""Money formatting helpers."""


def _amount_text(amount_cents: int) -> str:
    sign = "-" if amount_cents < 0 else ""
    absolute = abs(int(amount_cents))
    return f"{sign}{absolute // 100}.{absolute % 100:02d}"


def format_money(amount_cents: int, currency: str = "USD") -> tuple[str, str]:
    return _amount_text(amount_cents), currency
'''

_SHOP_CART_OLD = '''from shop.formatting import format_money


def cart_total(items):
    return sum(int(item["price_cents"]) * int(item["qty"]) for item in items)


def cart_summary(items):
    return f"Total: {format_money(cart_total(items))}"
'''

_SHOP_CART_NEW = '''from shop.formatting import format_money


def cart_total(items):
    return sum(int(item["price_cents"]) * int(item["qty"]) for item in items)


def cart_summary(items, currency: str = "USD") -> str:
    amount, cur = format_money(cart_total(items), currency)
    return f"Total: {cur} {amount}"
'''

_SHOP_RECEIPT_OLD = '''from shop.cart import cart_total
from shop.formatting import format_money


def receipt_lines(items):
    lines = []
    for item in items:
        line_total = int(item["price_cents"]) * int(item["qty"])
        lines.append(f"{item['name']}: {format_money(line_total)}")
    lines.append(f"Grand total: {format_money(cart_total(items))}")
    return lines
'''

_SHOP_RECEIPT_NEW = '''from shop.cart import cart_total
from shop.formatting import format_money


def receipt_lines(items, currency: str = "USD"):
    lines = []
    for item in items:
        line_total = int(item["price_cents"]) * int(item["qty"])
        amount, cur = format_money(line_total, currency)
        lines.append(f"{item['name']}: {cur} {amount}")
    total_amount, cur = format_money(cart_total(items), currency)
    lines.append(f"Grand total: {cur} {total_amount}")
    return lines
'''

_SHOP_REPORT_OLD = '''from shop.cart import cart_total
from shop.formatting import format_money


def report_header(items):
    count = sum(int(item["qty"]) for item in items)
    return f"Report: {count} units, total {format_money(cart_total(items))}"
'''

_SHOP_REPORT_NEW = '''from shop.cart import cart_total
from shop.formatting import format_money


def report_header(items, currency: str = "USD") -> str:
    count = sum(int(item["qty"]) for item in items)
    amount, cur = format_money(cart_total(items), currency)
    return f"Report: {count} units, total {cur} {amount}"
'''

_TEST_CONTRACT = '''from shop.cart import cart_summary
from shop.formatting import format_money
from shop.receipt import receipt_lines
from shop.report import report_header

ITEMS = [
    {"name": "A", "price_cents": 1000, "qty": 2},
    {"name": "B", "price_cents": 500, "qty": 1},
]


def test_format_money_contract():
    assert format_money(1200) == ("12.00", "USD")
    assert format_money(5, "IDR") == ("0.05", "IDR")
    assert format_money(-50, "IDR") == ("-0.50", "IDR")
    assert format_money(0) == ("0.00", "USD")


def test_cart_summary_uses_contract():
    assert cart_summary(ITEMS) == "Total: USD 25.00"
    assert cart_summary(ITEMS, "IDR") == "Total: IDR 25.00"


def test_receipt_lines_use_contract():
    assert receipt_lines(ITEMS) == [
        "A: USD 20.00",
        "B: USD 5.00",
        "Grand total: USD 25.00",
    ]
    assert receipt_lines(ITEMS, "IDR")[0] == "A: IDR 20.00"


def test_report_header_uses_contract():
    assert report_header(ITEMS) == "Report: 3 units, total USD 25.00"
    assert report_header(ITEMS, "IDR") == "Report: 3 units, total IDR 25.00"
'''

_INVENTORY_BUGGY = '''"""Simple inventory reservation."""


class InsufficientStock(ValueError):
    pass


def reserve_stock(stock: dict[str, int], sku: str, qty: int) -> dict[str, int]:
    """Return a new stock mapping with ``qty`` units reserved for ``sku``."""
    if qty <= 0:
        raise ValueError("qty must be positive")
    if sku not in stock:
        raise KeyError(sku)
    available = int(stock[sku])
    if available <= qty:
        raise InsufficientStock(f"insufficient stock for {sku}")
    updated = dict(stock)
    updated[sku] = available - qty
    return updated
'''

_INVENTORY_FIXED = _INVENTORY_BUGGY.replace("if available <= qty:", "if available < qty:")

_TEST_INVENTORY = '''from app.inventory import InsufficientStock, reserve_stock


def _raises(exc_type, fn):
    try:
        fn()
    except exc_type:
        return True
    return False


def test_reserve_exact_available_stock():
    assert reserve_stock({"SKU-1": 5}, "SKU-1", 5) == {"SKU-1": 0}


def test_reserve_partial_does_not_mutate_input():
    original = {"SKU-1": 5, "SKU-2": 2}
    result = reserve_stock(original, "SKU-1", 2)
    assert result == {"SKU-1": 3, "SKU-2": 2}
    assert original == {"SKU-1": 5, "SKU-2": 2}


def test_reserve_validation_and_insufficient():
    assert _raises(ValueError, lambda: reserve_stock({"A": 1}, "A", 0))
    assert _raises(KeyError, lambda: reserve_stock({"A": 1}, "B", 1))
    assert _raises(InsufficientStock, lambda: reserve_stock({"A": 4}, "A", 5))
'''


def _build_specs() -> dict[str, ScenarioSpec]:
    failure_log = _build_large_failure_log()
    return {
        "A": ScenarioSpec(
            scenario="A",
            title=SCENARIO_TITLES["A"],
            prompt=(
                "Scenario A (single-file bug fix). The repository has a failing "
                "unit test because apply_discount() in app/pricing.py uses floor "
                "rounding instead of the documented half-up rounding. Fix "
                "app/pricing.py so all tests in tests/test_pricing.py pass. Edit "
                "files directly; do not rely on shell commands."
            ),
            expected_tests=3,
            files={
                "app/__init__.py": '"""Dummy shop package."""\n',
                "app/pricing.py": _PRICING_BUGGY,
                "tests/test_pricing.py": _TEST_PRICING,
            },
            solution_files={"app/pricing.py": _PRICING_FIXED},
        ),
        "B": ScenarioSpec(
            scenario="B",
            title=SCENARIO_TITLES["B"],
            prompt=(
                "Scenario B (cross-file refactor). Refactor the money formatting "
                "contract across the shop package:\n"
                "- shop.formatting.format_money(amount_cents, currency='USD') "
                "must return a tuple (amount_text, currency), e.g. "
                "format_money(1200) == ('12.00', 'USD') and "
                "format_money(-50, 'IDR') == ('-0.50', 'IDR').\n"
                "- shop.cart.cart_summary(items, currency='USD') must return "
                "'Total: <CUR> <amount>'.\n"
                "- shop.receipt.receipt_lines(items, currency='USD') must format "
                "every line as '<name>: <CUR> <amount>' and the final line as "
                "'Grand total: <CUR> <amount>'.\n"
                "- shop.report.report_header(items, currency='USD') must return "
                "'Report: <count> units, total <CUR> <amount>'.\n"
                "Update all call sites and make tests/test_contract.py pass. Edit "
                "files directly; do not rely on shell commands."
            ),
            expected_tests=4,
            files={
                "shop/__init__.py": '"""Dummy shop package."""\n',
                "shop/formatting.py": _SHOP_FORMATTING_OLD,
                "shop/cart.py": _SHOP_CART_OLD,
                "shop/receipt.py": _SHOP_RECEIPT_OLD,
                "shop/report.py": _SHOP_REPORT_OLD,
                "tests/test_contract.py": _TEST_CONTRACT,
            },
            solution_files={
                "shop/formatting.py": _SHOP_FORMATTING_NEW,
                "shop/cart.py": _SHOP_CART_NEW,
                "shop/receipt.py": _SHOP_RECEIPT_NEW,
                "shop/report.py": _SHOP_REPORT_NEW,
            },
        ),
        "C": ScenarioSpec(
            scenario="C",
            title=SCENARIO_TITLES["C"],
            prompt=(
                "Scenario C (debug large log). A test run failed; its full output "
                "is in logs/failure.log (more than 500 lines with repeated "
                "warnings and a stack trace). Diagnose the root cause and fix "
                "app/inventory.py so all tests in tests/test_inventory.py pass. "
                "Edit files directly; do not rely on shell commands."
            ),
            expected_tests=3,
            files={
                "app/__init__.py": '"""Dummy inventory package."""\n',
                "app/inventory.py": _INVENTORY_BUGGY,
                "logs/failure.log": failure_log,
                "tests/test_inventory.py": _TEST_INVENTORY,
            },
            solution_files={"app/inventory.py": _INVENTORY_FIXED},
            log_lines=len(failure_log.splitlines()),
        ),
    }


SCENARIO_SPECS: dict[str, ScenarioSpec] = _build_specs()


def get_scenario_spec(scenario: str) -> ScenarioSpec:
    key = str(scenario).upper()
    spec = SCENARIO_SPECS.get(key)
    if spec is None:
        raise ValueError(f"unknown scenario: {scenario!r}")
    return spec


def _write_text(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        handle.write(content)


def materialize_scenario(scenario: str, destination: str | Path) -> Path:
    """Write an isolated copy of the scenario fixture repository."""
    spec = get_scenario_spec(scenario)
    root = Path(destination)
    root.mkdir(parents=True, exist_ok=True)
    for relative, content in spec.files.items():
        _write_text(root / relative, content)
    return root


def apply_mock_solution(scenario: str, workspace: str | Path) -> None:
    """Apply the reference solution (used only by the non-Gate mock path)."""
    spec = get_scenario_spec(scenario)
    root = Path(workspace)
    for relative, content in spec.solution_files.items():
        _write_text(root / relative, content)


def _tail(text: str, limit: int = 600) -> str:
    cleaned = str(text or "").strip()
    if len(cleaned) <= limit:
        return cleaned
    return "..." + cleaned[-limit:]


_TEST_COUNT_RE = {
    "passed": re.compile(r"(\d+) passed\b"),
    "failed": re.compile(r"(\d+) failed\b"),
    "errors": re.compile(r"(\d+) errors?\b"),
    "skipped": re.compile(r"(\d+) skipped\b"),
    "xfailed": re.compile(r"(\d+) xfailed\b"),
    "xpassed": re.compile(r"(\d+) xpassed\b"),
}


def _count(summary: str, key: str) -> int:
    match = _TEST_COUNT_RE[key].search(summary)
    return int(match.group(1)) if match else 0


def run_fixture_tests(
    workspace: str | Path,
    *,
    scenario: str | None = None,
    timeout_sec: float = 90.0,
    runner: Callable[..., subprocess.CompletedProcess[str]] | None = None,
) -> TestOutcome:
    """Run the fixture repository's real pytest suite and parse its result."""
    root = Path(workspace)
    expected = SCENARIO_SPECS[scenario.upper()].expected_tests if scenario else 0
    command = [
        sys.executable,
        "-m",
        "pytest",
        "-q",
        "--tb=short",
        "-p",
        "no:cacheprovider",
    ]
    env = clean_env()
    env["PYTEST_DISABLE_PLUGIN_AUTOLOAD"] = "1"
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    started = time.perf_counter()
    try:
        if runner is not None:
            proc = runner(command, cwd=str(root), env=env, timeout=timeout_sec)
        else:
            proc = subprocess.run(
                command,
                cwd=str(root),
                env=env,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=timeout_sec,
            )
    except subprocess.TimeoutExpired:
        duration = int((time.perf_counter() - started) * 1000)
        total = max(1, expected)
        return TestOutcome(
            executed=True,
            returncode=None,
            tests_total=total,
            tests_passed=0,
            tests_failed=total,
            task_passed=False,
            test_pass_rate=0.0,
            duration_ms=duration,
            output_tail=f"pytest timed out after {timeout_sec}s",
        )
    except Exception as exc:  # pragma: no cover - defensive
        duration = int((time.perf_counter() - started) * 1000)
        total = max(1, expected)
        return TestOutcome(
            executed=False,
            returncode=None,
            tests_total=total,
            tests_passed=0,
            tests_failed=total,
            task_passed=False,
            test_pass_rate=0.0,
            duration_ms=duration,
            output_tail=_tail(f"{type(exc).__name__}: {exc}"),
        )
    duration = int((time.perf_counter() - started) * 1000)
    combined = f"{proc.stdout or ''}\n{proc.stderr or ''}"
    non_empty = [line.strip() for line in combined.splitlines() if line.strip()]
    summary_line = next(
        (
            line
            for line in reversed(non_empty)
            if re.search(
                r"\b(?:passed|failed|errors?|skipped|xfailed|xpassed)\b", line
            )
        ),
        "",
    )
    summary = summary_line or "\n".join(non_empty)[-1000:]
    passed = _count(summary, "passed")
    failed = _count(summary, "failed")
    errors = _count(summary, "errors")
    skipped = _count(summary, "skipped")
    xfailed = _count(summary, "xfailed")
    xpassed = _count(summary, "xpassed")
    failures = failed + errors + xfailed
    if proc.returncode == 0:
        total = passed + failures + skipped + xpassed
        if passed == 0 and total == 0 and expected:
            passed = expected
            total = expected
        task_passed = total > 0 and failures == 0
    else:
        total = max(expected, passed + failures + skipped + xpassed)
        if failures == 0 and passed < max(1, expected):
            failures = max(1, expected - passed)
            total = max(total, passed + failures)
        task_passed = False
    total = max(1, total)
    test_pass_rate = float(passed) / float(total)
    return TestOutcome(
        executed=True,
        returncode=int(proc.returncode),
        tests_total=total,
        tests_passed=passed,
        tests_failed=failures,
        task_passed=task_passed,
        test_pass_rate=test_pass_rate,
        duration_ms=duration,
        output_tail=_tail(combined),
    )
