"""Tests for the DeltaHarness A/B/C benchmark script (FR-15 / PRD 3.1)."""

from __future__ import annotations

import csv
import importlib.util
import json
import re
import sys
from pathlib import Path
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parents[1]
BENCH_PATH = ROOT / "benchmarks" / "bench_ab.py"
CONFIG_PATH = ROOT / "harness.config.json"


def _load_bench_module():
    spec = importlib.util.spec_from_file_location("delta_harness_bench_ab", BENCH_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


bench = _load_bench_module()


# --- Formula & pricing helpers ----------------------------------------------


def test_effective_cost_matches_formula_with_computed_ratio() -> None:
    result = bench.effective_cost(
        p_miss=100.0,
        p_hit=10.0,
        p_write=5.0,
        t_miss=1000.0,
        t_hit=200.0,
        t_write=400.0,
    )
    # E = 1000 + (10/100)*200 + (5/100)*400 = 1040
    assert result.ratio == pytest.approx(0.1)
    assert result.effective == pytest.approx(1040.0)
    data = result.as_dict()
    assert data == {
        "p_miss": 100.0,
        "p_hit": 10.0,
        "p_write": 5.0,
        "ratio": pytest.approx(0.1),
        "t_miss": 1000.0,
        "t_hit": 200.0,
        "t_write": 400.0,
        "E": pytest.approx(1040.0),
    }


def test_effective_cost_explicit_ratio_only_affects_t_hit_term() -> None:
    result = bench.effective_cost(
        p_miss=200.0,
        p_hit=50.0,
        p_write=10.0,
        ratio=0.25,
        t_miss=100.0,
        t_hit=400.0,
        t_write=1000.0,
    )
    # 100 + 0.25*400 + (10/200)*1000 = 100 + 100 + 50 = 250
    assert result.ratio == 0.25
    assert result.effective == pytest.approx(250.0)


@pytest.mark.parametrize("p_miss", [0.0, -1.0, -3250.0])
def test_effective_cost_rejects_non_positive_p_miss(p_miss: float) -> None:
    with pytest.raises(ValueError, match="p_miss must be > 0"):
        bench.effective_cost(p_miss=p_miss, p_hit=10.0)


def test_verified_ratio_matches_prd_cache_pricing() -> None:
    deepseek = bench.verified_ratio("kenari/deepseek-v4-1-flash-1214")
    muse = bench.verified_ratio("kenari/muse-ember-1-1")
    assert deepseek == pytest.approx(95.0 / 3250.0)
    assert deepseek == pytest.approx(0.029231, abs=1e-6)
    assert muse == pytest.approx(50.0 / 1500.0)
    assert muse == pytest.approx(0.033333, abs=1e-6)
    with pytest.raises(KeyError, match="no verified cache ratio"):
        bench.verified_ratio("unknown/model")


def test_pricing_from_config_executor_and_planner() -> None:
    config = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    executor = bench.pricing_from_config(config, "kenari/muse-ember-1-1")
    assert executor.p_miss == 1500.0
    assert executor.p_hit == 50.0
    assert executor.p_write == 0.0
    assert executor.p_out == 5500.0
    assert executor.currency == "IDR"

    planner = bench.pricing_from_config(config, "kenari/deepseek-v4-1-flash-1214")
    assert planner.p_miss == 3250.0
    assert planner.p_hit == 95.0
    assert planner.p_write == 0.0
    assert planner.p_out == 6000.0

    with pytest.raises(KeyError, match="not found in config pricing"):
        bench.pricing_from_config(config, "unknown/model")


# --- Mock benchmark runs ----------------------------------------------------


def test_run_benchmark_mock_three_scenarios_and_metadata() -> None:
    report = bench.run_benchmark(
        mock=True,
        config_path=CONFIG_PATH,
        run_id="test-run",
        output_dir=None,
    )
    assert report["run_id"] == "test-run"
    assert report["mode"] == "mock"
    assert report["harness_version"] == "0.4.0"
    assert report["gateway_version"] == "0.6.3"
    assert report["gateway_buffer_tokens"] == 2000
    assert report["model_id"] == "kenari/muse-ember-1-1"
    assert report["model_role"] == "executor"
    assert report["currency"] == "IDR"
    assert report["pricing_per_1m"] == {
        "miss": 1500.0,
        "hit": 50.0,
        "write": 0.0,
        "out": 5500.0,
    }
    verified = report["verified_ratio"]
    assert verified["model_id"] == "kenari/muse-ember-1-1"
    assert verified["p_hit"] == 50.0
    assert verified["p_miss"] == 1500.0
    assert verified["ratio"] == pytest.approx(50.0 / 1500.0)
    assert report["reference_ratios"] == [0.1, 0.25]

    results = report["results"]
    assert [row["scenario"] for row in results] == ["A", "B", "C"]
    assert [row["variant"] for row in results] == ["A", "B", "C"]
    for row in results:
        assert row["run_id"] == "test-run"
        assert row["mode"] == "mock"
        assert row["harness_version"] == "0.4.0"
        assert row["gateway_version"] == "0.6.3"
        assert row["gateway_buffer_tokens"] == 2000
        assert row["model_id"] == "kenari/muse-ember-1-1"
        assert row["model_role"] == "executor"
        assert row["provider"] == "kenari"
        assert row["usage_status"] == "exact"
        assert row["completion_tokens"] == row["output_tokens"]
        assert row["raw_input_tokens_reported"] == row["raw_input_tokens"]
        assert row["raw_output_tokens_reported"] == row["output_tokens"]
        # Buffer correction: raw input reported is above the corrected input.
        assert row["raw_input_tokens"] >= row["input_tokens"]
        assert row["raw_input_tokens"] - row["input_tokens"] <= 2000
        assert row["task_checks"] == 2
        assert row["rehydration_count"] in (0, 1, 2)
        assert 0.0 <= row["prompt_cache_hit_ratio"] <= 1.0
        assert 0.0 <= row["tier0_compression_yield"] <= 1.0
        assert 0.0 <= row["task_pass_rate"] <= 1.0
        assert row["cost_estimate_idr"] > 0

        # Effective cost fields: verified + both reference ratios.
        t_miss = row["input_tokens"] - row["cached_tokens"]
        t_hit = row["cached_tokens"]
        for key, ratio in (
            ("verified", 50.0 / 1500.0),
            ("ref_0.1", 0.1),
            ("ref_0.25", 0.25),
        ):
            assert row[f"ratio_{key}"] == pytest.approx(ratio, abs=1e-6)
            expected = t_miss + ratio * t_hit
            assert row[f"effective_cost_{key}"] == pytest.approx(expected, rel=1e-6)

        # cost_estimate_idr uses miss/hit/output prices from config.
        expected_cost = (
            t_miss * 1500.0 + t_hit * 50.0 + row["output_tokens"] * 5500.0
        ) / 1_000_000.0
        assert row["cost_estimate_idr"] == pytest.approx(expected_cost, rel=1e-6)

    a, b, c = results
    assert a["cached_tokens"] == 0
    assert a["prompt_cache_hit_ratio"] == 0.0
    assert a["tier0_compression_yield"] == 0.0
    assert a["tier0_compiled_bytes"] == a["tier0_raw_bytes"]
    assert a["rehydration_count"] == 0
    assert a["task_pass_rate"] == pytest.approx(0.5)
    assert b["rehydration_count"] == 1
    assert b["prompt_cache_hit_ratio"] == pytest.approx(0.45, abs=1e-3)
    assert b["tier0_compression_yield"] > 0.0
    assert b["task_pass_rate"] == pytest.approx(0.5)
    assert c["rehydration_count"] == 2
    assert c["prompt_cache_hit_ratio"] == pytest.approx(0.75, abs=1e-3)
    assert c["tier0_compression_yield"] > 0.0
    assert c["task_pass_rate"] == pytest.approx(1.0)
    # Scenario C caches more of the prompt than B, and B more than A.
    assert a["cached_tokens"] < b["cached_tokens"] < c["cached_tokens"]

    aggregate = report["aggregate"]
    assert aggregate["scenarios"] == 3
    assert aggregate["rehydration_count"] == 3
    assert aggregate["task_pass_rate"] == pytest.approx(4.0 / 6.0)
    assert aggregate["tier0_compression_yield"] == pytest.approx(
        (a["tier0_compression_yield"] + b["tier0_compression_yield"] + c["tier0_compression_yield"]) / 3.0,
        abs=1e-5,
    )


def test_run_benchmark_scenario_filter_variant_and_overrides() -> None:
    report = bench.run_benchmark(
        mock=True,
        scenarios=["B"],
        variant="custom-v",
        config_path=CONFIG_PATH,
        run_id="filtered",
        buffer_tokens=1234,
        gateway_version="9.9.9",
    )
    assert report["run_id"] == "filtered"
    assert report["gateway_buffer_tokens"] == 1234
    assert report["gateway_version"] == "9.9.9"
    assert len(report["results"]) == 1
    row = report["results"][0]
    assert row["scenario"] == "B"
    assert row["variant"] == "custom-v"
    assert row["gateway_buffer_tokens"] == 1234
    assert row["gateway_version"] == "9.9.9"
    assert row["raw_input_tokens"] - row["input_tokens"] <= 1234


def test_run_benchmark_planner_role_uses_deepseek_pricing() -> None:
    report = bench.run_benchmark(
        mock=True,
        scenarios=["A"],
        role="planner",
        config_path=CONFIG_PATH,
        run_id="planner-run",
    )
    assert report["model_id"] == "kenari/deepseek-v4-1-flash-1214"
    assert report["model_role"] == "planner"
    assert report["pricing_per_1m"] == {
        "miss": 3250.0,
        "hit": 95.0,
        "write": 0.0,
        "out": 6000.0,
    }
    verified = report["verified_ratio"]
    assert verified["p_hit"] == 95.0
    assert verified["p_miss"] == 3250.0
    assert verified["ratio"] == pytest.approx(95.0 / 3250.0)
    row = report["results"][0]
    assert row["model_id"] == "kenari/deepseek-v4-1-flash-1214"
    assert row["ratio_verified"] == pytest.approx(95.0 / 3250.0, abs=1e-6)
    expected = row["input_tokens"] + (95.0 / 3250.0) * row["cached_tokens"]
    assert row["effective_cost_verified"] == pytest.approx(expected, rel=1e-6)
    expected_cost = (
        row["input_tokens"] * 3250.0 + row["output_tokens"] * 6000.0
    ) / 1_000_000.0
    assert row["cost_estimate_idr"] == pytest.approx(expected_cost, rel=1e-6)


def test_run_benchmark_unknown_role_and_scenario_raise() -> None:
    with pytest.raises(ValueError, match="unknown role"):
        bench.run_benchmark(mock=True, role="nope", config_path=CONFIG_PATH)
    with pytest.raises(ValueError, match="unknown scenario"):
        bench.run_benchmark(mock=True, scenarios=["Z"], config_path=CONFIG_PATH)


def test_run_benchmark_mock_does_not_touch_network(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fail(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("live path must not be used in mock mode")

    monkeypatch.setattr(bench, "_run_live_scenario", fail)
    report = bench.run_benchmark(
        mock=True, scenarios=["A"], config_path=CONFIG_PATH, run_id="offline"
    )
    assert report["mode"] == "mock"
    assert report["results"][0]["mode"] == "mock"


# --- Export & CLI -----------------------------------------------------------


def test_export_report_writes_json_and_csv(tmp_path: Path) -> None:
    report = bench.run_benchmark(
        mock=True, config_path=CONFIG_PATH, run_id="export-run"
    )
    json_path, csv_path = bench.export_report(report, output_dir=tmp_path)
    assert json_path == tmp_path / "bench_export-run.json"
    assert csv_path == tmp_path / "bench_export-run.csv"
    assert json_path.exists() and csv_path.exists()

    loaded = json.loads(json_path.read_text(encoding="utf-8"))
    assert loaded == report

    with csv_path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        fieldnames = reader.fieldnames or []
        rows = list(reader)
    assert len(rows) == 3
    for required in (
        "run_id",
        "scenario",
        "variant",
        "gateway_version",
        "gateway_buffer_tokens",
        "model_id",
        "model_role",
        "input_tokens",
        "cached_tokens",
        "output_tokens",
        "completion_tokens",
        "prompt_cache_hit_ratio",
        "tier0_compression_yield",
        "rehydration_count",
        "task_pass_rate",
        "effective_cost_verified",
        "effective_cost_ref_0.1",
        "effective_cost_ref_0.25",
        "ratio_verified",
        "ratio_ref_0.1",
        "ratio_ref_0.25",
        "mode",
        "harness_version",
    ):
        assert required in fieldnames
    assert [row["scenario"] for row in rows] == ["A", "B", "C"]
    for row in rows:
        assert row["run_id"] == "export-run"
        assert row["mode"] == "mock"
        assert row["gateway_version"] == "0.6.3"
        assert row["gateway_buffer_tokens"] == "2000"
        assert float(row["completion_tokens"]) == float(row["output_tokens"])
        assert float(row["ratio_ref_0.1"]) == pytest.approx(0.1)
        assert float(row["ratio_ref_0.25"]) == pytest.approx(0.25)
        assert float(row["ratio_verified"]) == pytest.approx(50.0 / 1500.0, abs=1e-6)


def test_main_mock_cli_exports_files_and_prints_table(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    default_results = ROOT / "benchmarks" / "results"
    existing_results = (
        set(default_results.rglob("*")) if default_results.exists() else set()
    )
    code = bench.main(
        [
            "--mock",
            "--config",
            str(CONFIG_PATH),
            "--output-dir",
            str(tmp_path),
            "--run-id",
            "cli-run",
        ]
    )
    assert code == 0
    output = capsys.readouterr().out
    assert "run_id=cli-run mode=mock model=kenari/muse-ember-1-1" in output
    assert "verified ratio: 50.0/1500.0 = 0.0333 (reference ratios: 0.1, 0.25)" in output
    assert "scenario variant input cached output" in output
    for scenario in ("A", "B", "C"):
        assert f"\n{scenario} {scenario} " in output
    assert "JSON:" in output and "CSV:" in output
    json_path = tmp_path / "bench_cli-run.json"
    csv_path = tmp_path / "bench_cli-run.csv"
    assert json_path.exists() and csv_path.exists()
    assert f"JSON: {json_path}" in output
    assert f"CSV: {csv_path}" in output
    loaded = json.loads(json_path.read_text(encoding="utf-8"))
    assert loaded["run_id"] == "cli-run"
    assert len(loaded["results"]) == 3
    after_results = (
        set(default_results.rglob("*")) if default_results.exists() else set()
    )
    assert after_results == existing_results


def test_main_mock_cli_supports_scenario_variant_and_planner(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    code = bench.main(
        [
            "--mock",
            "--config",
            str(CONFIG_PATH),
            "--scenario",
            "B",
            "--variant",
            "var-x",
            "--role",
            "planner",
            "--output-dir",
            str(tmp_path),
            "--run-id",
            "cli-b",
        ]
    )
    assert code == 0
    output = capsys.readouterr().out
    assert "verified ratio: 95.0/3250.0" in output
    assert "\nB var-x " in output
    loaded = json.loads((tmp_path / "bench_cli-b.json").read_text(encoding="utf-8"))
    assert len(loaded["results"]) == 1
    assert loaded["results"][0]["scenario"] == "B"
    assert loaded["results"][0]["variant"] == "var-x"
    assert loaded["model_role"] == "planner"


# --- Source hygiene ---------------------------------------------------------


def test_bench_source_has_no_hardcoded_api_keys() -> None:
    source = BENCH_PATH.read_text(encoding="utf-8")
    assert "API_KEY_ENV" in source
    assert "os.environ" in source
    secret_patterns = (
        r"sk-[A-Za-z0-9_-]{16,}",
        r"ghp_[A-Za-z0-9]{20,}",
        r"github_pat_[A-Za-z0-9_]{20,}",
        r"xox[baprs]-[A-Za-z0-9-]{10,}",
        r"AKIA[0-9A-Z]{16}",
    )
    for pattern in secret_patterns:
        assert re.search(pattern, source) is None, f"hardcoded secret pattern {pattern}"
    assert "NINE_ROUTER_API_KEY=" not in source
    assert "Bearer " in source  # built at runtime from env only
