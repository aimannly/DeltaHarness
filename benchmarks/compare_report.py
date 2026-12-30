"""Aggregation, Gate evaluation, report export and table formatting."""

from __future__ import annotations

import csv
import json
from collections.abc import Mapping, Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from compare_harnesses import (
    HARNESS_DELTA,
    HARNESS_OPENCODE_DCP,
    HARNESS_OPENCODE_PLAIN,
    HARNESSES,
    OPENCODE_CLI_SPEC,
    OPENCODE_VERSION,
    DCP_PLUGIN_SPEC,
    HARNESS_VERSION,
    REFERENCE_RATIOS,
)

ROOT = Path(__file__).resolve().parents[1]
SCENARIOS: tuple[str, ...] = ("A", "B", "C", "D")
GATE_RUNS = 10
GATE_COST_REDUCTION_MIN = 0.30
GATE_FAILURE_SLACK = 1  # Gate v0.1: at most 1 more failure than plain per 30 runs
GATE_VERSIONS: tuple[str, ...] = ("v0.1", "v0.2", "v0.3", "v0.4")
GATE_V0_4_MIN_RUNS = 10  # Gate v0.4 matrix: 4 scenarios x 10 runs x 3 harnesses

ROW_FIELDS: tuple[str, ...] = (
    "run_id",
    "harness",
    "harness_label",
    "harness_version",
    "plugin",
    "opencode_version",
    "scenario",
    "run_index",
    "mode",
    "harness_executed",
    "harness_returncode",
    "harness_duration_ms",
    "harness_timed_out",
    "dcp_plugin_loaded",
    "dcp_pruned",
    "dcp_prune_tokens_est",
    "test_duration_ms",
    "tests_executed",
    "tests_total",
    "tests_passed",
    "tests_failed",
    "test_pass_rate",
    "task_passed",
    "task_pass_rate",
    "fixture_tampered",
    "fixture_tamper_details",
    "usage_status",
    "input_tokens",
    "cached_tokens",
    "output_tokens",
    "tier0_saved_tokens_est",
    "esgl_saved_tokens_est",
    "rehydration_count",
    "effective_cost_verified",
    "effective_cost_ref_0.1",
    "effective_cost_ref_0.25",
    "cost_estimate_idr",
    "handoff_checked",
    "usage_report_matches_telemetry",
    "run_dir",
    "workspace_path",
    "harness_stdout_path",
    "harness_stderr_path",
    "ledger_export_path",
    "error",
)
CSV_FIELDS = ROW_FIELDS


def _row_task_passed(row: Mapping[str, Any]) -> bool:
    """Timed-out harness runs can never count as a passed task."""
    return bool(row.get("task_passed")) and not bool(
        row.get("harness_timed_out")
    )


def _stats(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    runs = len(rows)
    passed = sum(1 for row in rows if _row_task_passed(row))
    timed_out = sum(1 for row in rows if bool(row.get("harness_timed_out")))
    tests_total = sum(int(row.get("tests_total") or 0) for row in rows)
    tests_passed = sum(int(row.get("tests_passed") or 0) for row in rows)
    tests_failed = sum(int(row.get("tests_failed") or 0) for row in rows)
    durations = [int(row.get("harness_duration_ms") or 0) for row in rows]
    costs = [
        float(row["cost_estimate_idr"])
        for row in rows
        if row.get("cost_estimate_idr") is not None
    ]
    return {
        "runs": runs,
        "runs_executed": sum(1 for row in rows if bool(row.get("harness_executed"))),
        "tests_executed_runs": sum(
            1 for row in rows if bool(row.get("tests_executed"))
        ),
        "task_passed": passed,
        "task_failed": runs - passed,
        "task_pass_rate": (passed / runs) if runs else 0.0,
        "harness_timed_out_runs": timed_out,
        "tests_total": tests_total,
        "tests_passed": tests_passed,
        "tests_failed": tests_failed,
        "test_case_pass_rate": (
            tests_passed / tests_total if tests_total else 0.0
        ),
        "mean_harness_duration_ms": (sum(durations) / runs) if runs else 0.0,
        "mean_cost_estimate_idr": (
            sum(costs) / len(costs) if costs else None
        ),
        "dcp_plugin_loaded_runs": sum(
            1 for row in rows if row.get("dcp_plugin_loaded") is True
        ),
        "dcp_pruned_runs": sum(
            1 for row in rows if row.get("dcp_pruned") is True
        ),
        "dcp_prune_tokens_est_total": sum(
            int(row.get("dcp_prune_tokens_est") or 0) for row in rows
        ),
    }


def _mean_cost(
    rows: Sequence[Mapping[str, Any]],
    harness: str,
    scenario: str,
    field: str,
) -> float | None:
    values = [
        float(row[field])
        for row in rows
        if row.get("harness") == harness
        and row.get("scenario") == scenario
        and row.get(field) is not None
    ]
    if not values:
        return None
    return sum(values) / len(values)


def _cost_reductions(rows: Sequence[Mapping[str, Any]]) -> dict[str, float | None]:
    result: dict[str, float | None] = {}
    fields = {
        "verified": "effective_cost_verified",
        "ref_0.1": "effective_cost_ref_0.1",
        "ref_0.25": "effective_cost_ref_0.25",
    }
    for key, field in fields.items():
        delta = _mean_cost(rows, HARNESS_DELTA, "C", field)
        plain = _mean_cost(rows, HARNESS_OPENCODE_PLAIN, "C", field)
        if delta is None or plain is None or plain <= 0:
            result[key] = None
        else:
            result[key] = (plain - delta) / plain
    return result


def aggregate_results(
    rows: Sequence[Mapping[str, Any]],
    *,
    expected_runs: int,
    scenarios: Sequence[str],
    harnesses: Sequence[str],
) -> dict[str, Any]:
    by_harness = {
        harness: _stats([row for row in rows if row.get("harness") == harness])
        for harness in harnesses
    }
    by_scenario = {
        scenario: _stats([row for row in rows if row.get("scenario") == scenario])
        for scenario in scenarios
    }
    by_cell: dict[str, dict[str, Any]] = {}
    for scenario in scenarios:
        for harness in harnesses:
            by_cell[f"{harness}:{scenario}"] = _stats(
                [
                    row
                    for row in rows
                    if row.get("harness") == harness
                    and row.get("scenario") == scenario
                ]
            )

    comparisons: dict[str, Any] = {}
    for baseline in (HARNESS_OPENCODE_PLAIN, HARNESS_OPENCODE_DCP):
        delta_stats = by_harness.get(HARNESS_DELTA, _stats([]))
        base_stats = by_harness.get(baseline, _stats([]))
        reductions = _cost_reductions_for_baseline(rows, baseline)
        comparisons[f"delta_vs_{baseline}"] = {
            "delta_pass_rate": delta_stats["task_pass_rate"],
            "baseline_pass_rate": base_stats["task_pass_rate"],
            "pass_rate_delta": (
                delta_stats["task_pass_rate"] - base_stats["task_pass_rate"]
            ),
            "delta_failures": delta_stats["task_failed"],
            "baseline_failures": base_stats["task_failed"],
            "failure_delta": (
                delta_stats["task_failed"] - base_stats["task_failed"]
            ),
            "scenario_C_cost_reduction": reductions,
        }

    overall = _stats(rows)
    overall.update(
        {
            "expected_runs": expected_runs,
            "by_harness": by_harness,
            "by_scenario": by_scenario,
            "by_cell": by_cell,
            "comparisons": comparisons,
        }
    )
    return overall


def _cost_reductions_for_baseline(
    rows: Sequence[Mapping[str, Any]], baseline: str
) -> dict[str, float | None]:
    result: dict[str, float | None] = {}
    fields = {
        "verified": "effective_cost_verified",
        "ref_0.1": "effective_cost_ref_0.1",
        "ref_0.25": "effective_cost_ref_0.25",
    }
    for key, field in fields.items():
        delta = _mean_cost(rows, HARNESS_DELTA, "C", field)
        base = _mean_cost(rows, baseline, "C", field)
        if delta is None or base is None or base <= 0:
            result[key] = None
        else:
            result[key] = (base - delta) / base
    return result


def _gate_blockers_for(
    *,
    mode: str,
    spec: Mapping[str, Any],
    rows: Sequence[Mapping[str, Any]],
    scenarios: Sequence[str],
    harnesses: Sequence[str],
) -> tuple[list[str], int]:
    blockers: list[str] = []
    if mode == "mock":
        blockers.append(
            "mock mode is smoke-only (applies reference solutions, no live harness); "
            "gate_valid=false"
        )
    elif mode != "live":
        blockers.append(f"unsupported mode: {mode!r}")

    runs = int(spec.get("runs_per_cell", 0) or 0)
    required_scenarios = tuple(scenarios)
    required_harnesses = tuple(harnesses)
    if mode == "live":
        if runs < GATE_RUNS:
            blockers.append(
                f"runs_per_cell={runs} < required {GATE_RUNS} "
                f"(10 runs x {len(required_scenarios)} x {len(required_harnesses)})"
            )
        if set(spec.get("scenarios") or []) != set(required_scenarios):
            blockers.append(
                f"scenarios must be {list(required_scenarios)}, "
                f"got {list(spec.get('scenarios') or [])}"
            )
        if set(harnesses) != set(HARNESSES):
            blockers.append(
                f"harnesses must be {list(HARNESSES)}, got {list(harnesses)}"
            )
        expected = runs * len(required_scenarios) * len(HARNESSES)
        if len(rows) != expected:
            blockers.append(f"expected {expected} result rows, got {len(rows)}")
        if any(row.get("mode") != "live" for row in rows):
            blockers.append("all result rows must be live runs for a Gate")
        if any(not bool(row.get("tests_executed")) for row in rows):
            blockers.append("every run must execute the real fixture pytest suite")
        for harness in HARNESSES:
            for scenario in required_scenarios:
                cell_rows = [
                    row
                    for row in rows
                    if row.get("harness") == harness
                    and row.get("scenario") == scenario
                ]
                if len(cell_rows) != runs:
                    blockers.append(
                        f"cell {harness}:{scenario} expected {runs} runs, "
                        f"got {len(cell_rows)}"
                    )
        unloaded_dcp = [
            f"{row.get('scenario')}#{row.get('run_index')}"
            for row in rows
            if row.get("harness") == HARNESS_OPENCODE_DCP
            and row.get("dcp_plugin_loaded") is not True
        ]
        if unloaded_dcp:
            blockers.append(
                "DCP plugin load was not proven by logs for: "
                + ", ".join(unloaded_dcp)
            )
        missing_prune_status = [
            f"{row.get('scenario')}#{row.get('run_index')}"
            for row in rows
            if row.get("harness") == HARNESS_OPENCODE_DCP
            and not isinstance(row.get("dcp_pruned"), bool)
        ]
        if missing_prune_status:
            blockers.append(
                "DCP pruning status is missing for: "
                + ", ".join(missing_prune_status)
            )
    return blockers, runs


def _resolve_gate_version(
    report: Mapping[str, Any],
    scenarios: Sequence[str],
) -> str:
    requested = str(report.get("gate_version") or "").strip().lower()
    if requested in GATE_VERSIONS:
        return requested
    if "D" in {str(item).upper() for item in scenarios}:
        return "v0.4"
    return "v0.1"


def evaluate_gate(
    report: Mapping[str, Any], *, gate_version: str | None = None
) -> dict[str, Any]:
    """Validate and evaluate the PRD Gate criteria for Skenario A-D.

    ``gate_version`` defaults to the report's ``gate_version`` field, then to
    ``v0.4`` when Skenario D is present, otherwise ``v0.1`` (legacy A-C matrix).
    """
    mode = str(report.get("mode", ""))
    spec = dict(report.get("spec", {}) or {})
    rows = list(report.get("results") or [])
    scenarios = list(spec.get("scenarios") or [])
    harnesses = list(spec.get("harnesses") or [])
    version = (
        str(gate_version).strip().lower()
        if gate_version is not None
        else _resolve_gate_version(report, scenarios)
    )
    if version not in GATE_VERSIONS:
        version = "v0.1"
    required_scenarios = (
        SCENARIOS if version == "v0.4" else SCENARIOS[:3]
    )
    if version == "v0.1" and "D" in {str(item).upper() for item in scenarios}:
        # Gate v0.1 evaluates the legacy A-C matrix; filter D rows from an
        # extended A-D report so old Gate results stay comparable.  Reports
        # that never contained D still fail the A-C scenario validation.
        rows = [row for row in rows if row.get("scenario") != "D"]
        spec = dict(spec)
        spec["scenarios"] = list(SCENARIOS[:3])
        spec["total_expected_runs"] = (
            int(spec.get("runs_per_cell", 0) or 0)
            * len(SCENARIOS[:3])
            * len(harnesses)
        )
        scenarios = list(SCENARIOS[:3])
    blockers, runs = _gate_blockers_for(
        mode=mode,
        spec=spec,
        rows=rows,
        scenarios=required_scenarios,
        harnesses=harnesses,
    )

    if version == "v0.4" and mode == "live":
        missing_d = [
            f"{row.get('harness')}:D#{row.get('run_index')}"
            for row in rows
            if row.get("harness") == HARNESS_DELTA
            and row.get("scenario") == "D"
            and not bool(row.get("handoff_checked"))
        ]
        if missing_d:
            blockers.append(
                "scenario D handoff evidence is missing for: "
                + ", ".join(missing_d)
            )
        usage_mismatch = [
            f"{row.get('harness')}:{row.get('scenario')}#{row.get('run_index')}"
            for row in rows
            if row.get("harness") == HARNESS_DELTA
            and row.get("usage_report_matches_telemetry") is False
        ]
        if usage_mismatch:
            blockers.append(
                "usage report totals do not match raw telemetry for: "
                + ", ".join(usage_mismatch)
            )

    gate_valid = not blockers and mode == "live"
    if not gate_valid:
        return {
            "gate_version": version,
            "gate_valid": False,
            "gate_passed": False,
            "status": "mock_not_gate" if mode == "mock" else "invalid",
            "blockers": blockers,
            "criteria": {},
            "gate_runs_required": GATE_RUNS,
        }

    by_harness = {
        harness: _stats([row for row in rows if row.get("harness") == harness])
        for harness in HARNESSES
    }
    delta_failures = by_harness[HARNESS_DELTA]["task_failed"]
    plain_failures = by_harness[HARNESS_OPENCODE_PLAIN]["task_failed"]
    allowed_failures = plain_failures + GATE_FAILURE_SLACK
    task_ok = delta_failures <= allowed_failures
    if not task_ok:
        blockers.append(
            f"DeltaHarness failures {delta_failures} exceed OpenCode plain "
            f"failures {plain_failures} + {GATE_FAILURE_SLACK} per 30 runs"
        )

    reductions = _cost_reductions(rows)
    cost_fields = (
        "effective_cost_verified",
        "effective_cost_ref_0.1",
        "effective_cost_ref_0.25",
    )
    incomplete_cost_rows: list[str] = []
    for harness in (
        HARNESS_DELTA,
        HARNESS_OPENCODE_PLAIN,
        HARNESS_OPENCODE_DCP,
    ):
        for row in rows:
            if row.get("harness") != harness or row.get("scenario") != "C":
                continue
            if row.get("usage_status") not in ("exact", "estimated") or any(
                row.get(field) is None for field in cost_fields
            ):
                incomplete_cost_rows.append(
                    f"{harness}:C#{row.get('run_index')}"
                )
    if incomplete_cost_rows:
        blockers.append(
            "incomplete scenario C cost telemetry for: "
            + ", ".join(incomplete_cost_rows)
        )
    cost_ok = not incomplete_cost_rows and all(
        value is not None and value >= GATE_COST_REDUCTION_MIN
        for value in reductions.values()
    )
    if not cost_ok:
        missing = [key for key, value in reductions.items() if value is None]
        if missing:
            blockers.append(
                "missing scenario C cost telemetry for ratio(s): "
                + ", ".join(missing)
            )
        low = [
            f"{key}={value:.1%}"
            for key, value in reductions.items()
            if value is not None and value < GATE_COST_REDUCTION_MIN
        ]
        if low:
            blockers.append(
                "scenario C effective cost reduction below 30%: " + ", ".join(low)
            )

    dcp_stats = by_harness[HARNESS_OPENCODE_DCP]
    plain_stats = by_harness[HARNESS_OPENCODE_PLAIN]
    dcp_rows = [
        row for row in rows if row.get("harness") == HARNESS_OPENCODE_DCP
    ]
    dcp_comparison = {
        "delta_pass_rate": by_harness[HARNESS_DELTA]["task_pass_rate"],
        "opencode_plain_pass_rate": plain_stats["task_pass_rate"],
        "opencode_dcp_pass_rate": dcp_stats["task_pass_rate"],
        "opencode_plain_failures": plain_failures,
        "opencode_dcp_failures": dcp_stats["task_failed"],
        "dcp_plugin_loaded_runs": sum(
            1 for row in dcp_rows if row.get("dcp_plugin_loaded") is True
        ),
        "dcp_pruned_runs": sum(
            1 for row in dcp_rows if row.get("dcp_pruned") is True
        ),
        "dcp_prune_tokens_est_total": sum(
            int(row.get("dcp_prune_tokens_est") or 0) for row in dcp_rows
        ),
        "scenario_C_cost_reduction_vs_plain": _cost_reductions_for_baseline(
            rows, HARNESS_OPENCODE_PLAIN
        ),
        "scenario_C_cost_reduction_vs_dcp": _cost_reductions_for_baseline(
            rows, HARNESS_OPENCODE_DCP
        ),
    }
    criteria: dict[str, Any] = {
        "task_pass_rate": {
            "passed": task_ok,
            "delta_failures": delta_failures,
            "opencode_plain_failures": plain_failures,
            "allowed_delta_failures": allowed_failures,
            "failure_slack": GATE_FAILURE_SLACK,
        },
        "scenario_C_cost_reduction": {
            "passed": cost_ok,
            "required_reduction": GATE_COST_REDUCTION_MIN,
            "reduction_by_ratio": reductions,
            "incomplete_cost_rows": incomplete_cost_rows,
        },
    }
    if version == "v0.4":
        by_scenario = {
            scenario: _stats(
                [row for row in rows if row.get("scenario") == scenario]
            )
            for scenario in required_scenarios
        }
        delta_scenario_d = _stats(
            [
                row
                for row in rows
                if row.get("scenario") == "D"
                and row.get("harness") == HARNESS_DELTA
            ]
        )
        d_ok = bool(delta_scenario_d["runs"]) and (
            delta_scenario_d["task_failed"] <= GATE_FAILURE_SLACK
        )
        handoff_rows = [
            row
            for row in rows
            if row.get("scenario") == "D" and row.get("harness") == HARNESS_DELTA
        ]
        handoff_ok = all(
            bool(row.get("handoff_checked")) for row in handoff_rows
        )
        usage_ok = not any(
            row.get("harness") == HARNESS_DELTA
            and row.get("usage_report_matches_telemetry") is False
            for row in rows
        )
        criteria["task_pass_rate_a_to_d"] = {
            "passed": bool(d_ok and handoff_ok),
            "by_scenario": {
                scenario: {
                    "runs": by_scenario[scenario]["runs"],
                    "task_failed": by_scenario[scenario]["task_failed"],
                    "task_pass_rate": by_scenario[scenario]["task_pass_rate"],
                }
                for scenario in required_scenarios
            },
            "scenario_D_delta_failures": delta_scenario_d["task_failed"],
            "scenario_D_handoff_checked": handoff_ok,
        }
        criteria["usage_report_matches_telemetry"] = {"passed": usage_ok}
        gate_passed = bool(task_ok and cost_ok and gate_valid and d_ok and handoff_ok and usage_ok)
    else:
        gate_passed = bool(task_ok and cost_ok and gate_valid)
    if not gate_passed and not blockers:
        blockers.append("gate criteria not met")
    return {
        "gate_version": version,
        "gate_valid": True,
        "gate_passed": gate_passed,
        "status": "passed" if gate_passed else "failed",
        "blockers": blockers,
        "gate_runs_required": GATE_RUNS,
        "criteria": criteria,
        "opencode_dcp_comparison": dcp_comparison,
    }


def _normalize_row(row: Mapping[str, Any]) -> dict[str, Any]:
    normalized = dict(row)
    if bool(normalized.get("harness_timed_out")):
        normalized["task_passed"] = False
        normalized["task_pass_rate"] = 0.0
    return normalized


def build_report(
    *,
    run_id: str,
    mode: str,
    runs_per_cell: int,
    scenarios: Sequence[str],
    harnesses: Sequence[str],
    rows: Sequence[Mapping[str, Any]],
    config: Mapping[str, Any],
    model_id: str,
    extra_metadata: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    normalized_rows = [_normalize_row(row) for row in rows]
    spec = {
        "runs_per_cell": runs_per_cell,
        "runs_required_for_gate": GATE_RUNS,
        "scenarios": list(scenarios),
        "harnesses": list(harnesses),
        "total_expected_runs": runs_per_cell * len(scenarios) * len(harnesses),
        "opencode_version": OPENCODE_VERSION,
        "opencode_cli": OPENCODE_CLI_SPEC,
        "dcp_plugin": DCP_PLUGIN_SPEC,
        "dcp_load_verification": "logs_must_show_initialized",
        "execution_order": "interleaved_per_run_rotated",
        "cache_isolation": "per_run_workspace_and_xdg_home",
        "pass_rate_source": "real_pytest",
        "harness_specs": {
            harness: _harness_spec(harness) for harness in harnesses
        },
        "model_id": model_id,
        "gateway_version": (config.get("gateway", {}) or {}).get("version", "0.6.3"),
        "gateway_buffer_tokens": (
            config.get("runtime", {}) or {}
        ).get("gateway_prompt_buffer_tokens", 2000),
    }
    report: dict[str, Any] = {
        "run_id": run_id,
        "mode": mode,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "harness_version": HARNESS_VERSION,
        "spec": spec,
        "results": normalized_rows,
        "aggregate": aggregate_results(
            normalized_rows,
            expected_runs=spec["total_expected_runs"],
            scenarios=scenarios,
            harnesses=harnesses,
        ),
    }
    dcp_rows = [
        row for row in rows if row.get("harness") == HARNESS_OPENCODE_DCP
    ]
    report["dcp_summary"] = {
        "runs": len(dcp_rows),
        "plugin_loaded_runs": sum(
            1 for row in dcp_rows if row.get("dcp_plugin_loaded") is True
        ),
        "plugin_not_loaded_runs": sum(
            1 for row in dcp_rows if row.get("dcp_plugin_loaded") is False
        ),
        "plugin_status_unknown_runs": sum(
            1
            for row in dcp_rows
            if not isinstance(row.get("dcp_plugin_loaded"), bool)
        ),
        "pruned_runs": sum(
            1 for row in dcp_rows if row.get("dcp_pruned") is True
        ),
        "not_pruned_runs": sum(
            1 for row in dcp_rows if row.get("dcp_pruned") is False
        ),
        "prune_status_unknown_runs": sum(
            1
            for row in dcp_rows
            if not isinstance(row.get("dcp_pruned"), bool)
        ),
        "prune_tokens_est_total": sum(
            int(row.get("dcp_prune_tokens_est") or 0) for row in dcp_rows
        ),
    }
    tampered_rows = [
        row for row in normalized_rows if bool(row.get("fixture_tampered"))
    ]
    report["fixture_integrity"] = {
        "tampered_runs": len(tampered_rows),
        "events": [
            {
                "scenario": row.get("scenario"),
                "harness": row.get("harness"),
                "run_index": row.get("run_index"),
                "details": list(row.get("fixture_tamper_details") or []),
            }
            for row in tampered_rows
        ],
    }
    timed_out_rows = [
        row for row in normalized_rows if bool(row.get("harness_timed_out"))
    ]
    report["timeout_summary"] = {
        "runs": len(normalized_rows),
        "timed_out_runs": len(timed_out_rows),
        "by_harness": {
            harness: sum(
                1
                for row in timed_out_rows
                if row.get("harness") == harness
            )
            for harness in harnesses
        },
    }
    gate_versions: dict[str, Any] = {}
    if {"A", "B", "C"} <= {str(item).upper() for item in scenarios}:
        gate_versions["v0.1"] = evaluate_gate(report, gate_version="v0.1")
    if "D" in {str(item).upper() for item in scenarios}:
        gate_versions["v0.4"] = evaluate_gate(report, gate_version="v0.4")
    gate = evaluate_gate(report)
    report["gate_version"] = gate["gate_version"]
    report["gate"] = gate
    report["gate_versions"] = gate_versions
    report["gate_valid"] = bool(gate["gate_valid"])
    report["gate_passed"] = bool(gate["gate_passed"])
    report["gate_status"] = gate["status"]
    report["gate_blockers"] = list(gate["blockers"])
    if extra_metadata:
        report.update(dict(extra_metadata))
    return report


def _harness_spec(harness: str) -> dict[str, Any]:
    from compare_harnesses import harness_metadata

    return harness_metadata(harness)


def _csv_value(value: Any) -> Any:
    if isinstance(value, (list, tuple)):
        return "; ".join(str(item) for item in value)
    if isinstance(value, Mapping):
        return json.dumps(value, ensure_ascii=False, sort_keys=True)
    return value


def _csv_fieldnames(report: Mapping[str, Any]) -> list[str]:
    base = list(CSV_FIELDS)
    seen = set(base)
    for row in report.get("results") or []:
        for key in row:
            if key not in seen:
                seen.add(key)
                base.append(key)
    return base


def export_report(
    report: Mapping[str, Any],
    *,
    output_dir: str | Path | None = None,
    json_path: str | Path | None = None,
    csv_path: str | Path | None = None,
) -> tuple[Path, Path]:
    directory = (
        Path(output_dir)
        if output_dir is not None
        else ROOT / "benchmarks" / "results"
    )
    directory.mkdir(parents=True, exist_ok=True)
    run_id = str(report.get("run_id") or "run")
    resolved_json = (
        Path(json_path)
        if json_path is not None
        else directory / f"compare_{run_id}.json"
    )
    resolved_csv = (
        Path(csv_path)
        if csv_path is not None
        else directory / f"compare_{run_id}.csv"
    )
    resolved_json.parent.mkdir(parents=True, exist_ok=True)
    resolved_csv.parent.mkdir(parents=True, exist_ok=True)
    resolved_json.write_text(
        json.dumps(report, indent=2, ensure_ascii=False, sort_keys=False) + "\n",
        encoding="utf-8",
    )
    fieldnames = _csv_fieldnames(report)
    with resolved_csv.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        for row in report.get("results") or []:
            writer.writerow(
                {key: _csv_value(row.get(key, "")) for key in fieldnames}
            )
    return resolved_json, resolved_csv


def format_table(report: Mapping[str, Any]) -> str:
    spec = report.get("spec", {}) or {}
    aggregate = report.get("aggregate", {}) or {}
    lines = [
        f"run_id={report.get('run_id')} mode={report.get('mode')} "
        f"gate_valid={str(bool(report.get('gate_valid')))} "
        f"gate_passed={str(bool(report.get('gate_passed')))} "
        f"runs={len(report.get('results') or [])}/"
        f"{spec.get('total_expected_runs')} "
        f"opencode={OPENCODE_VERSION} dcp_plugin={DCP_PLUGIN_SPEC}"
    ]
    lines.append(
        "pass_rate_source="
        f"{spec.get('pass_rate_source')} expected_matrix="
        f"{spec.get('runs_per_cell')}x{len(spec.get('scenarios') or [])}x"
        f"{len(spec.get('harnesses') or [])}"
    )
    lines.append(
        "harness scenario runs passed pass_rate tests_passed tests_total cost_idr mean"
    )
    by_cell = aggregate.get("by_cell", {}) or {}
    for harness in spec.get("harnesses") or []:
        for scenario in spec.get("scenarios") or []:
            stats = by_cell.get(f"{harness}:{scenario}", {})
            mean_cost = stats.get("mean_cost_estimate_idr")
            cost_text = (
                f"{float(mean_cost):.4f}" if mean_cost is not None else "unknown"
            )
            lines.append(
                f"{harness} {scenario} {stats.get('runs', 0)} "
                f"{stats.get('task_passed', 0)} "
                f"{float(stats.get('task_pass_rate', 0.0)):.2f} "
                f"{stats.get('tests_passed', 0)} {stats.get('tests_total', 0)} "
                f"{cost_text}"
            )
    dcp_summary = report.get("dcp_summary", {}) or {}
    if dcp_summary.get("runs"):
        lines.append(
            f"dcp_evidence: plugin_loaded_runs="
            f"{dcp_summary.get('plugin_loaded_runs', 0)}/{dcp_summary.get('runs', 0)} "
            f"plugin_status_unknown="
            f"{dcp_summary.get('plugin_status_unknown_runs', 0)} "
            f"dcp_pruned_runs="
            f"{dcp_summary.get('pruned_runs', 0)}/{dcp_summary.get('runs', 0)} "
            f"prune_status_unknown="
            f"{dcp_summary.get('prune_status_unknown_runs', 0)} "
            f"dcp_prune_tokens_est_total="
            f"{dcp_summary.get('prune_tokens_est_total', 0)}"
        )
    comparisons = aggregate.get("comparisons", {}) or {}
    for baseline in (HARNESS_OPENCODE_PLAIN, HARNESS_OPENCODE_DCP):
        key = f"delta_vs_{baseline}"
        comparison = comparisons.get(key)
        if not isinstance(comparison, Mapping):
            continue
        reductions = comparison.get("scenario_C_cost_reduction", {}) or {}
        lines.append(
            f"{key}: pass_rate_delta="
            f"{float(comparison.get('pass_rate_delta', 0.0)):+.3f} "
            f"failures={comparison.get('delta_failures')} vs "
            f"{comparison.get('baseline_failures')} "
            f"scenario_C_E_reduction_verified="
            f"{_pct(reductions.get('verified'))} "
            f"ref_0.1={_pct(reductions.get('ref_0.1'))} "
            f"ref_0.25={_pct(reductions.get('ref_0.25'))}"
        )
    blockers = report.get("gate_blockers") or []
    if blockers:
        lines.append("gate_blockers: " + "; ".join(str(item) for item in blockers))
    integrity = report.get("fixture_integrity", {}) or {}
    if integrity.get("tampered_runs"):
        lines.append(
            "fixture_tampering: tampered_runs="
            f"{integrity.get('tampered_runs')}"
        )
    timeouts = report.get("timeout_summary", {}) or {}
    if timeouts.get("runs"):
        by_harness = timeouts.get("by_harness", {}) or {}
        breakdown = " ".join(
            f"{harness}={int(by_harness.get(harness, 0) or 0)}"
            for harness in spec.get("harnesses") or []
        )
        line = (
            "timeouts: timed_out_runs="
            f"{timeouts.get('timed_out_runs', 0)}/{timeouts.get('runs', 0)}"
        )
        if breakdown:
            line += f" by_harness=[{breakdown}]"
        lines.append(line)
    return "\n".join(lines)


def _pct(value: Any) -> str:
    if value is None:
        return "n/a"
    return f"{float(value):.1%}"


__all__ = [
    "CSV_FIELDS",
    "GATE_COST_REDUCTION_MIN",
    "GATE_FAILURE_SLACK",
    "GATE_RUNS",
    "ROW_FIELDS",
    "SCENARIOS",
    "aggregate_results",
    "build_report",
    "evaluate_gate",
    "export_report",
    "format_table",
]
