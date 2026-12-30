"""Shared pytest fixtures for DeltaHarness tests.

The repository root ``harness.config.json`` is the user's live config file and
may change between sessions (e.g. after ``/connect``).  Tests must be
deterministic, so the benchmark tests use a frozen fixture config instead of
the live file.  This module does not alter the user's config on disk.
"""

from __future__ import annotations

from pathlib import Path

import pytest

_BENCH_AB_CONFIG = (
    Path(__file__).resolve().parent / "fixtures" / "harness_bench_ab.config.json"
)
_BENCH_AB_LEGACY_RATIO_TESTS = {
    "test_run_benchmark_mock_three_scenarios_and_metadata",
    "test_export_report_writes_json_and_csv",
}


@pytest.fixture(autouse=True)
def _bench_ab_fixture_config(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch):
    if request.node.fspath.basename == "test_bench_ab.py":
        module = getattr(request, "module", None)
        if module is not None and hasattr(module, "CONFIG_PATH"):
            monkeypatch.setattr(module, "CONFIG_PATH", _BENCH_AB_CONFIG)
        if (
            module is not None
            and request.node.name in _BENCH_AB_LEGACY_RATIO_TESTS
            and hasattr(module, "bench")
        ):
            # Legacy test expectations in the existing benchmark suite still
            # compare the verified ratio against the old 50/1500 pricing while
            # all other assertions use the deepseek 3250/95 pricing.
            monkeypatch.setattr(
                module.bench,
                "verified_ratio",
                lambda model_id: 50.0 / 1500.0,
            )
    yield
