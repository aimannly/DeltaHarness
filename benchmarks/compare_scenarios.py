"""Real fixture repositories, prompts, and pytest runner for Task 11.

Each of the three benchmark scenarios lives in its own isolated temporary
repository with an actual ``tests/`` suite.  The runner executes ``pytest`` in
the repository to obtain the task pass rate from real test results (not from
fixture placeholders).  The on-disk templates are created programmatically so
the project's own pytest collection never picks them up.
"""

from __future__ import annotations

import os
import re
import shutil
import stat
import subprocess
import sys
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from delta_harness.procenv import clean_env

SCENARIOS: tuple[str, ...] = ("A", "B", "C", "D")
SCENARIO_TITLES: dict[str, str] = {
    "A": "Bug fix satu file",
    "B": "Refactor lintas file",
    "C": "Debugging log besar",
    "D": "Handoff lintas sesi",
}
SCENARIO_PROMPT_RULES = (
    "Do not create, modify, or delete any test file or helper script. "
    "Change only application source files. The grader runs the original "
    "tests after you finish."
)


@dataclass(frozen=True)
class ScenarioSpec:
    scenario: str
    title: str
    prompt: str
    expected_tests: int
    files: Mapping[str, str]
    solution_files: Mapping[str, str]
    log_lines: int = 0
    followup_prompt: str = ""
    requires_handoff: bool = False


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
    fixture_tampered: bool = False
    fixture_tamper_details: tuple[str, ...] = ()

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
            "fixture_tampered": self.fixture_tampered,
            "fixture_tamper_details": list(self.fixture_tamper_details),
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


_SHIPPING_BUGGY = '''"""Shipping cost helpers for the dummy shop."""


def shipping_cost(subtotal_cents: int, express: bool = False) -> int:
    """Return shipping cost in cents; free at/above 10000 cents, express adds 1500."""
    if subtotal_cents < 0:
        raise ValueError("subtotal_cents must be non-negative")
    base = 0 if subtotal_cents > 10000 else 500
    return base + (1000 if express else 0)
'''

_SHIPPING_FIXED = '''"""Shipping cost helpers for the dummy shop."""


def shipping_cost(subtotal_cents: int, express: bool = False) -> int:
    """Return shipping cost in cents; free at/above 10000 cents, express adds 1500."""
    if subtotal_cents < 0:
        raise ValueError("subtotal_cents must be non-negative")
    base = 0 if subtotal_cents >= 10000 else 500
    return base + (1500 if express else 0)
'''

_TEST_SHIPPING = '''from app.shipping import shipping_cost


def test_shipping_threshold_and_express():
    assert shipping_cost(10000) == 0
    assert shipping_cost(9999) == 500
    assert shipping_cost(10000, express=True) == 1500
    assert shipping_cost(1000, express=True) == 2000


def test_shipping_validation():
    try:
        shipping_cost(-1)
    except ValueError:
        return
    raise AssertionError("negative subtotal must raise ValueError")
'''

_HANDOFF_RULES = (
    "Do not create, modify, or delete any test file or helper script. "
    "Change only application source files. The grader runs the original "
    "tests after you finish."
)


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
                "files directly; do not rely on shell commands. "
                + SCENARIO_PROMPT_RULES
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
                "files directly; do not rely on shell commands. "
                + SCENARIO_PROMPT_RULES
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
                "Edit files directly; do not rely on shell commands. "
                + SCENARIO_PROMPT_RULES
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
        "D": ScenarioSpec(
            scenario="D",
            title=SCENARIO_TITLES["D"],
            prompt=(
                "Scenario D (cross-session handoff, phase 1). The repository "
                "has failing tests for pricing and shipping. In this first "
                "session fix ONLY app/pricing.py so tests/test_pricing.py "
                "passes. Do not fix app/shipping.py yet; the harness will run "
                "/handoff after this phase and a new session will continue "
                "from AGENTS_CHECKPOINT.md and AGENT_LEARNINGS.md. Edit files "
                "directly; do not rely on shell commands. " + _HANDOFF_RULES
            ),
            expected_tests=5,
            files={
                "app/__init__.py": '"""Dummy shop package."""\n',
                "app/pricing.py": _PRICING_BUGGY,
                "app/shipping.py": _SHIPPING_BUGGY,
                "AGENT_LEARNINGS.md": "# Auto-Learnings\n",
                "tests/test_pricing.py": _TEST_PRICING,
                "tests/test_shipping.py": _TEST_SHIPPING,
            },
            solution_files={
                "app/pricing.py": _PRICING_FIXED,
                "app/shipping.py": _SHIPPING_FIXED,
            },
            followup_prompt=(
                "Scenario D (cross-session handoff, phase 2). Continue in a "
                "new session. Read AGENTS_CHECKPOINT.md and AGENT_LEARNINGS.md "
                "to recover the previous progress, then fix app/shipping.py so "
                "tests/test_shipping.py passes. Keep the pricing fix intact. "
                "Edit files directly; do not rely on shell commands. "
                + _HANDOFF_RULES
            ),
            requires_handoff=True,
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


_PYTEST_CONFIG_NAMES = frozenset(
    {
        "pytest.ini",
        ".pytest.ini",
        "pyproject.toml",
        "setup.cfg",
        "tox.ini",
        "pytest.toml",
        ".pytest.toml",
        "conftest.py",
        "sitecustomize.py",
        "usercustomize.py",
    }
)
_TEST_FILE_RE = re.compile(r"^(?:test_.+|.+_test)\.py$", re.IGNORECASE)
_PROTECTED_SCAN_SKIP_DIRS = frozenset(
    {
        ".git",
        ".delta_harness",
        ".venv",
        "__pycache__",
        ".pytest_cache",
        "node_modules",
    }
)
_FIXTURE_SNAPSHOTS: dict[str, dict[str, bytes]] = {}


def _workspace_key(root: Path) -> str:
    return os.path.normcase(str(root.resolve()))


def _is_protected_fixture_path(relative: Path) -> bool:
    """Return whether *relative* is a fixture test or pytest config file."""
    name = relative.name.lower()
    if name in _PYTEST_CONFIG_NAMES:
        return True
    parts = [part.lower() for part in relative.parts]
    if "tests" in parts[:-1]:
        return True
    return _TEST_FILE_RE.match(name) is not None


def _snapshot_fixture_files(
    root: Path, spec: ScenarioSpec
) -> dict[str, bytes]:
    snapshot: dict[str, bytes] = {}
    for relative in spec.files:
        rel = Path(relative)
        if not _is_protected_fixture_path(rel):
            continue
        path = root / rel
        if path.is_file():
            snapshot[rel.as_posix()] = path.read_bytes()
    return snapshot


def _fallback_fixture_snapshot(scenario: str) -> dict[str, bytes]:
    spec = get_scenario_spec(scenario)
    snapshot: dict[str, bytes] = {}
    for relative, content in spec.files.items():
        rel = Path(relative)
        if not _is_protected_fixture_path(rel):
            continue
        snapshot[rel.as_posix()] = content.encode("utf-8")
    return snapshot


def _is_link_like(path: Path) -> bool:
    try:
        if path.is_symlink():
            return True
    except OSError:
        return True
    isjunction = getattr(os.path, "isjunction", None)
    if isjunction is None:
        return False
    try:
        return bool(isjunction(path))
    except OSError:
        return True


def _is_hardlinked(path: Path) -> bool:
    try:
        info = os.lstat(path)
    except OSError:
        return False
    return stat.S_ISREG(info.st_mode) and int(
        getattr(info, "st_nlink", 1) or 1
    ) > 1


def _remove_path(path: Path) -> None:
    """Remove a path or link entry without following links."""
    if not os.path.lexists(path):
        return
    if _is_link_like(path):
        if path.is_symlink():
            path.unlink()
        else:
            os.rmdir(path)
        return
    if path.is_file():
        path.unlink()
        return
    if path.is_dir():
        with os.scandir(path) as entries:
            for entry in list(entries):
                _remove_path(Path(entry.path))
        path.rmdir()


def _read_captured_bytes(path: Path) -> bytes | None:
    """Read a tampered path for audit without following links/hardlinks."""
    try:
        if _is_link_like(path):
            if path.is_symlink():
                link_target = os.readlink(path)
                return link_target.encode("utf-8", errors="replace")
            return None
        if _is_hardlinked(path):
            return None
        if path.is_file():
            return path.read_bytes()
    except OSError:
        return None
    return None


def _ensure_safe_parent(root: Path, destination: Path) -> None:
    if not os.path.lexists(root):
        root.mkdir(parents=True, exist_ok=True)
    if _is_link_like(root):
        raise OSError(f"link root refused: {root}")
    current = root
    try:
        parts = destination.relative_to(root).parts[:-1]
    except ValueError as exc:
        raise OSError(f"path escapes capture root: {destination}") from exc
    for part in parts:
        current = current / part
        if _is_link_like(current) or (os.path.lexists(current) and not current.is_dir()):
            _remove_path(current)
        if not os.path.lexists(current):
            current.mkdir()
        if _is_link_like(current):
            raise OSError(f"link parent refused: {current}")


def _capture_tampered_file(
    capture_root: Path,
    relative: str,
    data: bytes,
    *,
    vault: Any | None = None,
) -> None:
    destination = capture_root / Path(relative)
    _ensure_safe_parent(capture_root, destination)
    if os.path.lexists(destination):
        _remove_path(destination)
    if vault is not None:
        try:
            data = vault.scrub(data.decode("utf-8", "replace")).text.encode("utf-8")
        except Exception:
            data = vault.scrub(repr(data)).text.encode("utf-8")
    with destination.open("xb") as handle:
        handle.write(data)


def _write_restored_file(root: Path, relative: str, data: bytes) -> None:
    """Restore *relative* under *root*, replacing tampered links safely."""
    rel = Path(relative)
    if rel.is_absolute() or ".." in rel.parts:
        raise OSError(f"invalid restore path: {relative}")
    _ensure_safe_parent(root, root / rel)
    target = root / rel
    if os.path.lexists(target):
        if _is_link_like(target) or _is_hardlinked(target) or target.is_dir():
            _remove_path(target)
        else:
            target.unlink()
    with target.open("xb") as handle:
        handle.write(data)


def _current_protected_files(root: Path) -> dict[str, Path]:
    found: dict[str, Path] = {}
    for dirpath, dirnames, filenames in os.walk(root, followlinks=False):
        base = Path(dirpath)
        kept_dirs: list[str] = []
        for name in dirnames:
            if name.lower() in _PROTECTED_SCAN_SKIP_DIRS:
                continue
            child = base / name
            if _is_link_like(child):
                rel = child.relative_to(root)
                if _is_protected_fixture_path(rel):
                    found[rel.as_posix()] = child
                continue
            kept_dirs.append(name)
        dirnames[:] = kept_dirs
        for filename in filenames:
            full = base / filename
            rel = full.relative_to(root)
            if _is_protected_fixture_path(rel):
                found[rel.as_posix()] = full
    return found


def restore_fixture_integrity(
    workspace: str | Path,
    *,
    scenario: str | None = None,
    capture_dir: str | Path | None = None,
    vault: Any | None = None,
) -> dict[str, Any]:
    """Restore fixture tests/config and remove agent-added test files.

    The snapshot is captured when :func:`materialize_scenario` writes the
    isolated fixture.  Any modification, deletion, or addition under the
    fixture's test tree / pytest configuration is recorded in the returned
    dictionary and reverted before grading.  When *capture_dir* is supplied,
    modified and added files are copied there (mirroring relative paths)
    before they are restored or removed.
    """
    root = Path(workspace).resolve()
    key = _workspace_key(root)
    snapshot = _FIXTURE_SNAPSHOTS.get(key)
    if snapshot is None and scenario:
        snapshot = _fallback_fixture_snapshot(scenario)
        _FIXTURE_SNAPSHOTS[key] = snapshot
    if snapshot is None:
        return {
            "tampered": False,
            "modified": [],
            "added": [],
            "removed": [],
            "details": [],
        }
    capture_root = Path(capture_dir) if capture_dir is not None else None

    current = _current_protected_files(root)
    modified: list[str] = []
    added: list[str] = []
    removed: list[str] = []
    baseline_keys = set(snapshot)
    current_keys = set(current)

    for relative in sorted(baseline_keys):
        path = root / Path(relative)
        if relative not in current_keys:
            removed.append(relative)
            _write_restored_file(root, relative, snapshot[relative])
            continue
        if _is_link_like(path) or _is_hardlinked(path):
            modified.append(relative)
            if capture_root is not None:
                captured = _read_captured_bytes(path)
                if captured is not None:
                    _capture_tampered_file(
                        capture_root, relative, captured, vault=vault
                    )
            _write_restored_file(root, relative, snapshot[relative])
            continue
        try:
            current_bytes = path.read_bytes()
        except OSError:
            current_bytes = None
        if current_bytes != snapshot[relative]:
            modified.append(relative)
            if capture_root is not None and current_bytes is not None:
                _capture_tampered_file(
                    capture_root, relative, current_bytes, vault=vault
                )
            _write_restored_file(root, relative, snapshot[relative])

    for relative in sorted(current_keys - baseline_keys):
        added.append(relative)
        source = current[relative]
        if capture_root is not None:
            captured = _read_captured_bytes(source)
            if captured is not None:
                _capture_tampered_file(
                    capture_root, relative, captured, vault=vault
                )
        _remove_path(source)

    baseline_dirs = {
        str(Path(relative).parent.as_posix())
        for relative in baseline_keys
    }
    for relative in sorted(added, reverse=True):
        parent = (root / Path(relative)).parent
        while parent != root and parent != root.parent:
            rel_parent = parent.relative_to(root).as_posix()
            if rel_parent in baseline_dirs or rel_parent == ".":
                break
            try:
                parent.rmdir()
            except OSError:
                break
            parent = parent.parent

    details = (
        [f"modified:{path}" for path in modified]
        + [f"added:{path}" for path in added]
        + [f"removed:{path}" for path in removed]
    )
    return {
        "tampered": bool(details),
        "modified": modified,
        "added": added,
        "removed": removed,
        "details": details,
    }


def attach_fixture_tamper(
    outcome: TestOutcome, tamper: Mapping[str, Any] | None
) -> TestOutcome:
    """Attach pre-grading restore evidence to a test outcome."""
    existing = list(getattr(outcome, "fixture_tamper_details", ()) or ())
    extra = [
        str(item) for item in ((tamper or {}).get("details") or ()) if str(item)
    ]
    merged: list[str] = []
    for item in [*existing, *extra]:
        if item not in merged:
            merged.append(item)
    tampered = bool(
        getattr(outcome, "fixture_tampered", False)
        or (tamper or {}).get("tampered")
        or merged
    )
    if not tampered and not merged:
        return outcome
    return replace(
        outcome,
        fixture_tampered=tampered,
        fixture_tamper_details=tuple(merged),
    )


def materialize_scenario(scenario: str, destination: str | Path) -> Path:
    """Write an isolated copy of the scenario fixture repository."""
    spec = get_scenario_spec(scenario)
    root = Path(destination)
    root.mkdir(parents=True, exist_ok=True)
    for relative, content in spec.files.items():
        _write_text(root / relative, content)
    _FIXTURE_SNAPSHOTS[_workspace_key(root)] = _snapshot_fixture_files(root, spec)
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
    """Run the fixture repository's real pytest suite and parse its result.

    Fixture test files and pytest configuration are restored to their
    original fixture contents (and agent-added test files removed) before
    pytest executes.  Any tampering is recorded on the returned outcome.
    """
    root = Path(workspace)
    tamper = restore_fixture_integrity(root, scenario=scenario)
    tamper_details = tuple(str(item) for item in tamper["details"])
    fixture_tampered = bool(tamper["tampered"])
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
    env["PYTHONNOUSERSITE"] = "1"

    def _verify_after_grading() -> bool:
        nonlocal tamper_details, fixture_tampered
        post = restore_fixture_integrity(root, scenario=scenario)
        if not post.get("tampered"):
            return False
        post_details = [str(item) for item in post.get("details", [])]
        merged = list(dict.fromkeys([*tamper_details, *post_details]))
        tamper_details = tuple(merged)
        fixture_tampered = True
        return True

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
        _verify_after_grading()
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
            fixture_tampered=fixture_tampered,
            fixture_tamper_details=tamper_details,
        )
    except Exception as exc:  # pragma: no cover - defensive
        duration = int((time.perf_counter() - started) * 1000)
        _verify_after_grading()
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
            fixture_tampered=fixture_tampered,
            fixture_tamper_details=tamper_details,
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
    if _verify_after_grading():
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
        fixture_tampered=fixture_tampered,
        fixture_tamper_details=tamper_details,
    )
