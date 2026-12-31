"""Head-to-head benchmark: DeltaHarness vs plain OpenCode vs OpenCode + DCP.

Matrix (Task 11 / PRD section 7-ish Gate v0.1):

* harnesses: `delta_harness`, `opencode_plain` (pinned OpenCode 2.6.4) and
  `opencode_dcp` (same pinned OpenCode plus `@tarquinen/opencode-dcp@3.2.2`);
* scenarios: A (single-file bug fix), B (cross-file refactor), C (large-log
  debugging);
* runs: 10 independent runs per scenario/harness cell (90 runs total).

Each live run gets a fresh isolated fixture repository, executes the real
harness against it, then runs the repository's real pytest suite to determine
the task pass rate.  Usage/cost telemetry is read from DeltaHarness's isolated
SQLite usage DB or parsed from OpenCode's `--format json` event stream.

`--mock` is a smoke path only: it applies the reference fixture solutions and
runs the real pytest suites without invoking any live harness or 9Router.  Mock
reports are always marked `gate_valid=false` (mock is not a Gate).
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sqlite3
import stat
import sys
import tempfile
import uuid
from collections.abc import Callable, Mapping, Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
BENCH_DIR = Path(__file__).resolve().parent
for _path in (str(SRC), str(BENCH_DIR)):
    if _path not in sys.path:
        sys.path.insert(0, _path)

from delta_harness import __version__ as HARNESS_VERSION  # noqa: E402
from delta_harness.auth import register_config_secrets  # noqa: E402
from delta_harness.compiler.vault import LocalTokenVault  # noqa: E402
from delta_harness.config import load_config  # noqa: E402
from delta_harness.ledger import db as ledger_db  # noqa: E402
from delta_harness.router import API_KEY_ENV, api_key_issue  # noqa: E402
import bench_ab as _bench_ab  # noqa: E402
from compare_harnesses import (  # noqa: E402
    DCP_PLUGIN_SPEC,
    DCP_PLUGIN_VERSION,
    HARNESS_DELTA,
    HARNESS_INFO,
    HARNESS_OPENCODE_DCP,
    HARNESS_OPENCODE_PLAIN,
    HARNESSES,
    OPENCODE_CLI_SPEC,
    OPENCODE_VERSION,
    REFERENCE_RATIOS,
    HarnessOutcome,
    OpencodeToolchain,
    compute_cost_fields,
    harness_metadata,
    parse_opencode_usage,
    read_dcp_evidence,
    read_delta_usage,
    resolve_opencode_toolchain,
    run_harness,
    scrub_text,
)
from compare_report import (  # noqa: E402
    GATE_COST_REDUCTION_MIN,
    GATE_FAILURE_SLACK,
    GATE_RUNS,
    SCENARIOS,
    build_report,
    evaluate_gate,
    export_report,
    format_table,
)
from compare_scenarios import (  # noqa: E402
    ScenarioSpec,
    TestOutcome,
    apply_mock_solution,
    attach_fixture_tamper,
    get_scenario_spec,
    materialize_scenario,
    restore_fixture_integrity,
    run_fixture_tests,
)

DEFAULT_RUNS = GATE_RUNS
DEFAULT_TIMEOUT_SEC = 600.0
DEFAULT_TOOLS_DIRNAME = "delta_harness_bench_tools"


def _tail(text: str, limit: int = 300) -> str:
    cleaned = str(text or "").strip()
    if len(cleaned) <= limit:
        return cleaned
    return "..." + cleaned[-limit:]


def _replace_env_secret(text: str) -> str:
    raw = str(text or "")
    key = os.environ.get(API_KEY_ENV)
    if key:
        stripped = key.strip()
        if stripped:
            raw = raw.replace(stripped, "[REDACTED]")
    return raw


def _redact_secret_text(text: str, vault: LocalTokenVault | None = None) -> str:
    raw = _replace_env_secret(text)
    return scrub_text(raw, vault)


def _artifact_root_for(
    output_dir: str | Path | None, run_id: str
) -> Path:
    base = (
        Path(output_dir)
        if output_dir is not None
        else ROOT / "benchmarks" / "results"
    )
    return base.resolve() / str(run_id) / "runs"


def _prepare_artifact_root(
    output_dir: str | Path | None, run_id: str
) -> Path:
    root = _artifact_root_for(output_dir, run_id)
    if root.exists():
        shutil.rmtree(root)
    root.mkdir(parents=True, exist_ok=True)
    return root


def _write_artifact_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        handle.write(text)


def _empty_ledger_export(reason: str) -> dict[str, Any]:
    return {
        "schema_version": 1,
        "available": False,
        "reason": reason,
        "session_id": None,
        "lane": None,
        "sessions": [],
        "turns": [],
        "turns_by_lane": {},
        "files": [],
        "receipts": [],
    }


def _export_delta_ledger(
    workspace: Path, *, vault: LocalTokenVault | None = None
) -> dict[str, Any]:
    ledger_path = workspace / ".delta_harness" / "ledger.db"
    if not ledger_path.is_file():
        return _empty_ledger_export("ledger database not found")
    conn: sqlite3.Connection | None = None
    try:
        conn = ledger_db.connect(ledger_path)
        export = ledger_db.export_audit(conn, vault=vault)
        export["available"] = True
        return export
    except (OSError, sqlite3.Error) as exc:
        return _empty_ledger_export(f"{type(exc).__name__}: {exc}")
    finally:
        if conn is not None:
            conn.close()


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


def _remove_path_safe(path: Path) -> None:
    if not os.path.lexists(path):
        return
    if _is_link_like(path):
        try:
            if path.is_symlink():
                path.unlink()
            else:
                os.rmdir(path)
        except OSError:
            pass
        return
    if path.is_dir():
        try:
            with os.scandir(path) as entries:
                for entry in list(entries):
                    _remove_path_safe(Path(entry.path))
            os.rmdir(path)
        except OSError:
            pass
        return
    try:
        path.unlink()
    except OSError:
        pass


def _scrub_artifact_tree(root: Path, vault: LocalTokenVault) -> None:
    """Scrub text files under an artifact directory in place, skipping links."""
    if not root.is_dir() or _is_link_like(root):
        return
    for current, dirs, names in os.walk(root, topdown=True, followlinks=False):
        base = Path(current)
        dirs[:] = [name for name in dirs if not _is_link_like(base / name)]
        for name in names:
            path = base / name
            if (
                _is_link_like(path)
                or _is_hardlinked(path)
                or not path.is_file()
            ):
                continue
            try:
                data = path.read_bytes()
                if b"\x00" in data[:4096]:
                    continue
                text = data.decode("utf-8", errors="replace")
                scrubbed = vault.scrub(text).text
                if scrubbed != text:
                    path.write_text(scrubbed, encoding="utf-8", newline="")
            except OSError:
                continue


def _persist_workspace(
    workspace: Path,
    destination: Path,
    *,
    move: bool,
    vault: LocalTokenVault | None = None,
) -> None:
    """Copy only scrubbed, non-secret workspace contents to artifacts."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    if os.path.lexists(destination):
        _remove_path_safe(destination)
    destination.mkdir(parents=True, exist_ok=True)
    skip_names = {
        ".env",
        "auth.json",
        "credentials.json",
        "secrets.json",
        "harness.config.json",
        "harness.config.jsonc",
        "opencode.json",
        "opencode.jsonc",
        ".npmrc",
        ".netrc",
        ".git-credentials",
        ".pypirc",
    }
    skip_dirs = {".delta_harness", ".git"}
    for current, dirs, names in os.walk(workspace, topdown=True, followlinks=False):
        base = Path(current)
        try:
            rel_base = base.relative_to(workspace)
        except ValueError:
            continue
        kept_dirs: list[str] = []
        for name in dirs:
            child = base / name
            if _is_link_like(child):
                continue
            if name in skip_dirs:
                continue
            kept_dirs.append(name)
        dirs[:] = kept_dirs
        for name in names:
            source = base / name
            rel = rel_base / name
            if rel.parts and rel.parts[0] == ".delta_harness":
                continue
            if name.lower() in skip_names or name.lower().startswith(".env."):
                continue
            if (
                _is_link_like(source)
                or _is_hardlinked(source)
                or not source.is_file()
            ):
                continue
            try:
                data = source.read_bytes()
            except OSError:
                continue
            if b"\x00" in data[:4096]:
                continue
            text = data.decode("utf-8", errors="replace")
            if vault is not None:
                text = vault.scrub(text).text
            target = destination / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(text, encoding="utf-8", newline="")
    ledger_source = workspace / ".delta_harness" / "ledger.db"
    if (
        ledger_source.is_file()
        and not _is_link_like(ledger_source)
        and not _is_hardlinked(ledger_source)
    ):
        export = _export_delta_ledger(workspace, vault=vault)
        payload = json.dumps(export, ensure_ascii=False, sort_keys=True)
        if vault is not None:
            payload = vault.scrub(payload).text
        db_dir = destination / ".delta_harness"
        db_dir.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(db_dir / "ledger.db")
        try:
            conn.execute(
                "CREATE TABLE IF NOT EXISTS audit_export (payload TEXT NOT NULL)"
            )
            conn.execute("DELETE FROM audit_export")
            conn.execute("INSERT INTO audit_export (payload) VALUES (?)", (payload,))
            conn.commit()
        finally:
            conn.close()
    if move:
        _remove_path_safe(workspace)


def _run_artifact_dir(
    artifact_root: Path, *, scenario: str, harness: str, run_index: int
) -> Path:
    return artifact_root / f"{scenario}-{harness}-run{run_index}"


def _save_run_artifacts(
    artifact_root: Path,
    *,
    run_id: str,
    scenario: str,
    harness: str,
    run_index: int,
    workspace: Path,
    outcome: HarnessOutcome | None,
    vault: LocalTokenVault,
    move_workspace: bool,
) -> dict[str, Any]:
    """Persist one run's workspace, scrubbed harness output and ledger."""
    run_dir = _run_artifact_dir(
        artifact_root,
        scenario=scenario,
        harness=harness,
        run_index=run_index,
    )
    run_dir.mkdir(parents=True, exist_ok=True)
    tampered_dir = run_dir / "tampered"
    tampered_dir.mkdir(parents=True, exist_ok=True)
    # Read the ledger from the original workspace before copying it so any
    # SQLite journal state is handled by the live connection.
    ledger_export = (
        _export_delta_ledger(workspace, vault=vault)
        if harness == HARNESS_DELTA
        else None
    )
    workspace_path = run_dir / "workspace"
    _persist_workspace(
        workspace, workspace_path, move=move_workspace, vault=vault
    )
    _scrub_artifact_tree(tampered_dir, vault)

    stdout_text = _redact_secret_text(
        outcome.stdout if outcome is not None else "", vault
    )
    stderr_text = _redact_secret_text(
        outcome.stderr if outcome is not None else "", vault
    )
    stdout_path = run_dir / "harness_stdout.txt"
    stderr_path = run_dir / "harness_stderr.txt"
    _write_artifact_text(stdout_path, stdout_text)
    _write_artifact_text(stderr_path, stderr_text)

    ledger_export_path: Path | None = None
    if ledger_export is not None:
        ledger_export_path = run_dir / "ledger_export.json"
        payload = json.dumps(ledger_export, indent=2, ensure_ascii=False) + "\n"
        _write_artifact_text(ledger_export_path, _redact_secret_text(payload, vault))

    return {
        "run_id": run_id,
        "scenario": scenario,
        "harness": harness,
        "run_index": run_index,
        "run_dir": str(run_dir),
        "workspace_path": str(workspace_path),
        "harness_stdout_path": str(stdout_path),
        "harness_stderr_path": str(stderr_path),
        "ledger_export_path": (
            str(ledger_export_path) if ledger_export_path is not None else None
        ),
    }


def _attach_artifact_paths(
    row: dict[str, Any], artifact: Mapping[str, Any]
) -> None:
    row["run_dir"] = artifact.get("run_dir")
    row["workspace_path"] = artifact["workspace_path"]
    row["harness_stdout_path"] = artifact["harness_stdout_path"]
    row["harness_stderr_path"] = artifact["harness_stderr_path"]
    row["ledger_export_path"] = artifact["ledger_export_path"]


def _normalize_scenarios(values: Sequence[str] | None) -> tuple[str, ...]:
    if not values:
        return SCENARIOS
    result: list[str] = []
    for value in values:
        key = str(value).strip().upper()
        if not key:
            continue
        if key not in SCENARIOS:
            raise ValueError(f"unknown scenario: {value!r}")
        if key not in result:
            result.append(key)
    if not result:
        raise ValueError("at least one scenario is required")
    return tuple(result)


def _normalize_harnesses(values: Sequence[str] | None) -> tuple[str, ...]:
    if not values:
        return HARNESSES
    result: list[str] = []
    for value in values:
        key = str(value).strip()
        if not key:
            continue
        if key not in HARNESSES:
            raise ValueError(f"unknown harness: {value!r}")
        if key not in result:
            result.append(key)
    if not result:
        raise ValueError("at least one harness is required")
    return tuple(result)


def _resolve_model(
    config: Mapping[str, Any], role: str, model_id: str | None
) -> str:
    models_cfg = config.get("models", {}) or {}
    role_cfg = models_cfg.get(role)
    if not isinstance(role_cfg, Mapping):
        raise ValueError(f"unknown role: {role!r}")
    if model_id is None:
        resolved = str(role_cfg.get("id") or "")
        if not resolved:
            raise ValueError(f"model role {role!r} has no id")
        return resolved
    resolved = str(model_id)
    if not resolved:
        raise ValueError("model_id must not be empty")
    return resolved


def _base_row(
    *,
    run_id: str,
    harness: str,
    scenario: str,
    run_index: int,
    mode: str,
) -> dict[str, Any]:
    info = harness_metadata(harness)
    return {
        "run_id": run_id,
        "harness": harness,
        "harness_label": info.get("label"),
        "harness_version": info.get("version"),
        "plugin": info.get("plugin"),
        "opencode_version": info.get("opencode_version"),
        "scenario": scenario,
        "run_index": run_index,
        "mode": mode,
        "harness_executed": False,
        "harness_returncode": None,
        "harness_duration_ms": 0,
        "harness_timed_out": False,
        "dcp_plugin_loaded": None,
        "dcp_pruned": None,
        "dcp_prune_tokens_est": None,
        "test_duration_ms": 0,
        "tests_executed": False,
        "tests_total": 0,
        "tests_passed": 0,
        "tests_failed": 0,
        "test_pass_rate": 0.0,
        "task_passed": False,
        "task_pass_rate": 0.0,
        "fixture_tampered": False,
        "fixture_tamper_details": [],
        "usage_status": "unknown",
        "input_tokens": None,
        "cached_tokens": None,
        "output_tokens": None,
        "tier0_saved_tokens_est": None,
        "esgl_saved_tokens_est": None,
        "rehydration_count": None,
        "effective_cost_verified": None,
        "effective_cost_ref_0.1": None,
        "effective_cost_ref_0.25": None,
        "cost_estimate_idr": None,
        "handoff_checked": None,
        "usage_report_matches_telemetry": None,
        "run_dir": None,
        "workspace_path": None,
        "harness_stdout_path": None,
        "harness_stderr_path": None,
        "ledger_export_path": None,
        "error": None,
    }


def _apply_usage(row: dict[str, Any], usage: Mapping[str, Any]) -> None:
    for key in (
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
    ):
        if key in usage:
            row[key] = usage[key]


def _apply_test_outcome(row: dict[str, Any], outcome: TestOutcome) -> None:
    row["test_duration_ms"] = int(getattr(outcome, "duration_ms", 0) or 0)
    row["tests_executed"] = bool(getattr(outcome, "executed", False))
    row["tests_total"] = int(getattr(outcome, "tests_total", 0) or 0)
    row["tests_passed"] = int(getattr(outcome, "tests_passed", 0) or 0)
    row["tests_failed"] = int(getattr(outcome, "tests_failed", 0) or 0)
    row["test_pass_rate"] = float(getattr(outcome, "test_pass_rate", 0.0) or 0.0)
    # A timed-out harness run is always a failed task for every harness, even
    # if pytest happened to pass after partial edits.
    passed = bool(getattr(outcome, "task_passed", False)) and not bool(
        row.get("harness_timed_out")
    )
    row["task_passed"] = passed
    row["task_pass_rate"] = 1.0 if passed else 0.0
    row["fixture_tampered"] = bool(
        getattr(outcome, "fixture_tampered", False)
    )
    row["fixture_tamper_details"] = [
        str(item)
        for item in (
            getattr(outcome, "fixture_tamper_details", ()) or ()
        )
    ]


def _apply_dcp_evidence(row: dict[str, Any], evidence: Mapping[str, Any]) -> None:
    row["dcp_plugin_loaded"] = bool(evidence.get("loaded"))
    row["dcp_pruned"] = bool(evidence.get("pruned"))
    row["dcp_prune_tokens_est"] = int(
        evidence.get("prune_tokens_est", 0) or 0
    )


def interleaved_harness_order(
    harnesses: Sequence[str],
    run_index: int,
    *,
    scenario_index: int = 0,
) -> list[str]:
    """Return a counterbalanced harness order for one benchmark run.

    Every ``run_index`` executes all harnesses as one interleaved block before
    the next ``run_index`` starts.  Rotating the starting position by
    ``(run_index - 1 + scenario_index) % len(harnesses)`` distributes each
    harness evenly across first/middle/last positions over the full matrix.
    Combined with per-run cache isolation, position/order cannot give any
    harness a warm-cache advantage.
    """
    items = list(harnesses)
    if not items:
        return []
    offset = (int(run_index) - 1 + int(scenario_index)) % len(items)
    return items[offset:] + items[:offset]


def _mock_usage(
    harness: str,
    scenario: str,
    run_index: int,
    *,
    config: Mapping[str, Any],
    model_id: str,
) -> dict[str, Any]:
    """Deterministic synthetic telemetry for the non-Gate mock smoke path."""
    scenario_scale = {"A": 1.0, "B": 1.35, "C": 1.75, "D": 1.5}.get(scenario, 1.0)
    base = {
        HARNESS_DELTA: (1800, 900, 160),
        HARNESS_OPENCODE_PLAIN: (6200, 600, 250),
        HARNESS_OPENCODE_DCP: (4300, 1300, 220),
    }[harness]
    input_tokens = int(base[0] * scenario_scale) + (run_index - 1) * 11
    cached_tokens = min(
        input_tokens, int(base[1] * scenario_scale) + (run_index - 1) * 5
    )
    output_tokens = base[2] + (run_index - 1) % 7
    cost = compute_cost_fields(config, model_id, input_tokens, cached_tokens, output_tokens)
    usage: dict[str, Any] = {
        "usage_status": "mock_synthetic",
        "input_tokens": input_tokens,
        "cached_tokens": cached_tokens,
        "output_tokens": output_tokens,
        "tier0_saved_tokens_est": 900 if harness == HARNESS_DELTA else 0,
        "esgl_saved_tokens_est": 400 if harness == HARNESS_DELTA else 0,
        "rehydration_count": 1 if harness == HARNESS_DELTA else 0,
    }
    usage.update(cost)
    return usage


def _run_mock_fixtures(
    scenarios: Sequence[str],
    *,
    test_runner: Callable[..., TestOutcome],
    vault: LocalTokenVault,
    seed_root: Path | None = None,
) -> tuple[dict[str, TestOutcome], dict[str, Path]]:
    outcomes: dict[str, TestOutcome] = {}
    seeds: dict[str, Path] = {}
    with tempfile.TemporaryDirectory(prefix="delta-bench-mock-") as temp_dir:
        root = Path(temp_dir)
        for scenario in scenarios:
            workspace = materialize_scenario(scenario, root / scenario)
            apply_mock_solution(scenario, workspace)
            tamper = restore_fixture_integrity(workspace, scenario=scenario)
            outcome = test_runner(workspace, scenario=scenario)
            outcome = attach_fixture_tamper(outcome, tamper)
            outcomes[scenario] = outcome
            if seed_root is not None:
                destination = seed_root / scenario
                _persist_workspace(
                    workspace, destination, move=False, vault=vault
                )
                seeds[scenario] = destination
            # Keep going on failed fixtures so the report records the honest
            # test result instead of aborting the whole smoke matrix.
    return outcomes, seeds


def _validate_live_preconditions() -> None:
    key = os.environ.get(API_KEY_ENV)
    if key is None or not key.strip():
        raise RuntimeError(
            f"{API_KEY_ENV} is required for live benchmark mode; "
            "use --mock for offline smoke runs"
        )
    issue = api_key_issue(key)
    if issue is not None:
        raise RuntimeError(f"{API_KEY_ENV} {issue}.")


def _prepare_live_toolchain(
    harnesses: Sequence[str],
    *,
    tools_dir: str | Path | None,
    opencode_bin: str | Path | None,
    npm_bin: str | Path | None,
    toolchain_resolver: Callable[..., OpencodeToolchain] | None,
) -> tuple[OpencodeToolchain | None, Path]:
    resolved_tools = (
        Path(tools_dir).resolve()
        if tools_dir is not None
        else Path(tempfile.gettempdir()) / DEFAULT_TOOLS_DIRNAME
    )
    needs_opencode = any(
        harness in (HARNESS_OPENCODE_PLAIN, HARNESS_OPENCODE_DCP)
        for harness in harnesses
    )
    if not needs_opencode:
        return None, resolved_tools
    resolver = toolchain_resolver or resolve_opencode_toolchain
    toolchain = resolver(
        resolved_tools,
        opencode_bin=opencode_bin,
        npm_bin=npm_bin,
    )
    if str(toolchain.version) != OPENCODE_VERSION:
        raise RuntimeError(
            f"OpenCode toolchain version {toolchain.version!r} does not match "
            f"pinned {OPENCODE_VERSION!r}"
        )
    if HARNESS_OPENCODE_DCP in harnesses:
        plugin_version = getattr(toolchain, "plugin_version", None)
        plugin_dir = getattr(toolchain, "plugin_dir", None)
        if str(plugin_version) != DCP_PLUGIN_VERSION:
            raise RuntimeError(
                f"DCP plugin {DCP_PLUGIN_SPEC} is not installed "
                f"(found version {plugin_version!r}, dir {plugin_dir!r})"
            )
        if plugin_dir is None or not Path(plugin_dir).is_dir():
            raise RuntimeError(
                f"DCP plugin {DCP_PLUGIN_SPEC} is not installed "
                f"(missing package directory: {plugin_dir!r})"
            )
    return toolchain, resolved_tools


def _compose_error(
    outcome: HarnessOutcome,
    test_outcome: TestOutcome,
    *,
    vault: LocalTokenVault,
    extra_errors: Sequence[str] = (),
) -> str | None:
    errors: list[str] = []
    if outcome.error:
        errors.append(str(outcome.error))
    elif outcome.timed_out:
        errors.append("harness timed out")
    if not outcome.executed and not outcome.error:
        errors.append("harness did not execute")
    if outcome.executed and outcome.returncode not in (0, None):
        detail = str(outcome.stderr or outcome.stdout or "").strip()
        message = f"harness exit code {outcome.returncode}"
        if detail:
            message += f": {_tail(detail, 300)}"
        errors.append(message)
    errors.extend(str(item) for item in extra_errors if item)
    if not test_outcome.task_passed:
        detail = _tail(test_outcome.output_tail, 300)
        message = (
            f"fixture tests failed "
            f"({test_outcome.tests_passed}/{test_outcome.tests_total})"
        )
        if detail:
            message += f": {detail}"
        errors.append(message)
    if not errors:
        return None
    return _redact_secret_text("; ".join(errors), vault)


def _delta_handoff_evidence(workspace: Path, scenario: str) -> bool | None:
    """Verify Scenario D produced a bounded 5-block AGENTS_CHECKPOINT.md."""
    if str(scenario).upper() != "D":
        return None
    from delta_harness.compiler.memory import CHECKPOINT_HEADINGS

    checkpoint = workspace / "AGENTS_CHECKPOINT.md"
    if not checkpoint.is_file():
        return False
    try:
        text = checkpoint.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return False
    return all(f"## {heading}" in text for heading in CHECKPOINT_HEADINGS)


def _usage_report_matches_telemetry(
    usage_db_path: Path,
    config: Mapping[str, Any],
    usage: Mapping[str, Any],
) -> bool | None:
    """Return whether FR-14 usage report totals equal raw telemetry sums."""
    if usage.get("usage_status") not in ("exact", "estimated"):
        return None
    if not usage_db_path.is_file():
        return False
    try:
        from datetime import date as _date

        from delta_harness import usage as usage_mod

        conn = sqlite3.connect(usage_db_path)
        conn.row_factory = sqlite3.Row
        try:
            report = usage_mod.build_usage_report(
                conn,
                days=1,
                today=_date.today(),
                config=config,
            )
        finally:
            conn.close()
    except Exception:
        return False
    total_in = sum(int(row.input_tokens or 0) for row in report.rows)
    total_cached = sum(int(row.cached_tokens or 0) for row in report.rows)
    total_out = sum(int(row.output_tokens or 0) for row in report.rows)
    return (
        total_in == int(usage.get("input_tokens") or 0)
        and total_cached == int(usage.get("cached_tokens") or 0)
        and total_out == int(usage.get("output_tokens") or 0)
    )


def _run_live_rows(
    scenarios: Sequence[str],
    harnesses: Sequence[str],
    *,
    runs: int,
    run_id: str,
    config: Mapping[str, Any],
    model_id: str,
    timeout_sec: float,
    toolchain: OpencodeToolchain | None,
    tools_dir: Path,
    harness_runner: Callable[..., HarnessOutcome],
    test_runner: Callable[..., TestOutcome],
    vault: LocalTokenVault,
    artifact_root: Path | None = None,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with tempfile.TemporaryDirectory(prefix="delta-bench-live-") as temp_dir:
        root = Path(temp_dir)
        for scenario_index, scenario in enumerate(scenarios):
            spec: ScenarioSpec = get_scenario_spec(scenario)
            for run_index in range(1, runs + 1):
                # Interleave all harnesses within each run index instead of
                # running one harness's whole cell before the next harness.
                order = interleaved_harness_order(
                    harnesses, run_index, scenario_index=scenario_index
                )
                for harness in order:
                    workspace = materialize_scenario(
                        scenario,
                        root / f"{scenario}-{harness}-run{run_index}",
                    )
                    row = _base_row(
                        run_id=run_id,
                        harness=harness,
                        scenario=scenario,
                        run_index=run_index,
                        mode="live",
                    )
                    runner_kwargs: dict[str, Any] = {}
                    if str(scenario).upper() == "D":
                        runner_kwargs["scenario"] = scenario
                        runner_kwargs["followup_prompt"] = (
                            spec.followup_prompt or None
                        )
                    outcome = harness_runner(
                        harness,
                        workspace,
                        spec.prompt,
                        config=config,
                        model_id=model_id,
                        timeout_sec=timeout_sec,
                        opencode_toolchain=toolchain,
                        tools_dir=tools_dir,
                        **runner_kwargs,
                    )
                    row["harness_executed"] = bool(outcome.executed)
                    row["harness_returncode"] = outcome.returncode
                    row["harness_duration_ms"] = int(outcome.duration_ms)
                    row["harness_timed_out"] = bool(outcome.timed_out)

                    if harness == HARNESS_DELTA:
                        usage = read_delta_usage(
                            workspace / ".delta_harness" / "global_usage.db",
                            config,
                            model_id,
                        )
                        row["handoff_checked"] = _delta_handoff_evidence(
                            workspace, scenario
                        )
                        row["usage_report_matches_telemetry"] = (
                            _usage_report_matches_telemetry(
                                workspace / ".delta_harness" / "global_usage.db",
                                config,
                                usage,
                            )
                        )
                    else:
                        usage = parse_opencode_usage(outcome.stdout, config, model_id)
                    _apply_usage(row, usage)

                    extra_errors: list[str] = []
                    if harness == HARNESS_OPENCODE_DCP:
                        evidence = read_dcp_evidence(workspace)
                        _apply_dcp_evidence(row, evidence)
                        if not row["dcp_plugin_loaded"]:
                            extra_errors.append(
                                f"DCP plugin {DCP_PLUGIN_SPEC} did not load: "
                                "logs do not contain 'DCP initialized' or "
                                "'DCP V2 initialized'"
                            )

                    run_dir = (
                        _run_artifact_dir(
                            artifact_root,
                            scenario=scenario,
                            harness=harness,
                            run_index=run_index,
                        )
                        if artifact_root is not None
                        else None
                    )
                    tamper = restore_fixture_integrity(
                        workspace,
                        scenario=scenario,
                        capture_dir=(
                            run_dir / "tampered"
                            if run_dir is not None
                            else None
                        ),
                        vault=vault,
                    )
                    test_outcome = test_runner(workspace, scenario=scenario)
                    test_outcome = attach_fixture_tamper(
                        test_outcome, tamper
                    )
                    _apply_test_outcome(row, test_outcome)
                    row["error"] = _compose_error(
                        outcome,
                        test_outcome,
                        vault=vault,
                        extra_errors=extra_errors,
                    )
                    if artifact_root is not None:
                        artifact = _save_run_artifacts(
                            artifact_root,
                            run_id=run_id,
                            scenario=scenario,
                            harness=harness,
                            run_index=run_index,
                            workspace=workspace,
                            outcome=outcome,
                            vault=vault,
                            move_workspace=False,
                        )
                        _attach_artifact_paths(row, artifact)
                    rows.append(row)
    return rows


def _metadata(
    config: Mapping[str, Any],
    model_id: str,
    role: str,
    *,
    mode: str,
    toolchain: OpencodeToolchain | None,
) -> dict[str, Any]:
    pricing = _bench_ab.pricing_from_config(config, model_id)
    runtime_cfg = config.get("runtime", {}) or {}
    gateway_cfg = config.get("gateway", {}) or {}
    verified_ratio: float | None
    try:
        verified_ratio = _bench_ab.verified_ratio(model_id)
    except KeyError:
        verified_ratio = None
    verified: dict[str, Any] = {
        "model_id": model_id,
        "p_hit": pricing.p_hit,
        "p_miss": pricing.p_miss,
        "ratio": verified_ratio,
        "note": (
            "verified p_hit/p_miss from PRD cache pricing"
            if verified_ratio is not None
            else "no verified ratio; reference ratios only"
        ),
    }
    metadata: dict[str, Any] = {
        "model_role": role,
        "currency": pricing.currency,
        "pricing_per_1m": {
            "miss": pricing.p_miss,
            "hit": pricing.p_hit,
            "write": pricing.p_write,
            "out": pricing.p_out,
        },
        "reference_ratios": list(REFERENCE_RATIOS),
        "verified_ratio": verified,
        "gateway_version": str(gateway_cfg.get("version", "0.6.3")),
        "gateway_buffer_tokens": int(
            runtime_cfg.get("gateway_prompt_buffer_tokens", 2000)
        ),
        "pass_rate_source": "real_pytest",
        "gate_thresholds": {
            "cost_reduction_min": GATE_COST_REDUCTION_MIN,
            "failure_slack_per_30_runs": GATE_FAILURE_SLACK,
        },
        "harness_catalog": {
            harness: harness_metadata(harness) for harness in HARNESS_INFO
        },
        "execution_order": {
            "scheme": (
                "scenario -> run_index -> rotated harness order "
                "(all harnesses execute in one interleaved run block)"
            ),
            "rotation": "(run_index - 1 + scenario_index) % len(harnesses)",
            "interleaved_per_run": True,
        },
        "cache_isolation": {
            "workspace": "fresh temporary fixture repository per run",
            "opencode_home": (
                "per-run sibling .<workspace>-opencode-home supplies isolated "
                "XDG_CONFIG_HOME/XDG_DATA_HOME/XDG_CACHE_HOME/XDG_STATE_HOME"
            ),
            "shared_paths": (
                "only pinned toolchain node_modules code is shared; user cache, "
                "data, state, logs and session state are never shared across runs"
            ),
            "dcp_config": (
                "workspace .opencode/dcp.jsonc with enabled=true, debug=true, "
                "autoUpdate=false"
            ),
        },
        "dcp_verification": {
            "required_log_markers": ["DCP initialized", "DCP V2 initialized"],
            "log_location": (
                "<per-run XDG_CONFIG_HOME>/opencode/logs/dcp/daily/*.log"
            ),
            "pruning_detection": (
                "DCP pruning logs or persisted session state "
                "(stats.totalPruneTokens, prune.tools, message blocks)"
            ),
        },
    }
    if mode == "mock":
        metadata["mock_note"] = (
            "Mock mode applies reference fixture solutions and executes real "
            "pytest suites offline; no live harness/gateway is invoked and "
            "gate_valid is always false."
        )
    elif toolchain is not None:
        metadata["live_toolchain"] = {
            "opencode_version": toolchain.version,
            "opencode_cli": OPENCODE_CLI_SPEC,
            "dcp_plugin": DCP_PLUGIN_SPEC,
            "dcp_plugin_version": toolchain.plugin_version,
        }
    return metadata


def run_benchmark(
    *,
    mock: bool = False,
    config_path: str | Path | None = None,
    model_id: str | None = None,
    role: str = "executor",
    run_id: str | None = None,
    runs: int = DEFAULT_RUNS,
    scenarios: Sequence[str] | None = None,
    harnesses: Sequence[str] | None = None,
    timeout_sec: float = DEFAULT_TIMEOUT_SEC,
    tools_dir: str | Path | None = None,
    opencode_bin: str | Path | None = None,
    npm_bin: str | Path | None = None,
    output_dir: str | Path | None = None,
    keep_workspaces: bool = False,
    harness_runner: Callable[..., HarnessOutcome] | None = None,
    test_runner: Callable[..., TestOutcome] | None = None,
    toolchain_resolver: Callable[..., OpencodeToolchain] | None = None,
) -> dict[str, Any]:
    """Run the 3-harness x 3-scenario comparison and return the JSON report."""
    resolved_runs = int(runs)
    if resolved_runs < 1:
        raise ValueError("runs must be >= 1")
    if timeout_sec <= 0:
        raise ValueError("timeout_sec must be > 0")
    path = (
        Path(config_path).resolve()
        if config_path is not None
        else (ROOT / "harness.config.json")
    )
    config = load_config(path)
    resolved_role = str(role or "executor").strip().lower()
    resolved_model = _resolve_model(config, resolved_role, model_id)
    # Validate pricing up front so bad model ids fail before any run starts.
    _bench_ab.pricing_from_config(config, resolved_model)

    resolved_scenarios = _normalize_scenarios(scenarios)
    resolved_harnesses = _normalize_harnesses(harnesses)
    resolved_run_id = run_id or (
        f"compare-{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}-"
        f"{uuid.uuid4().hex[:6]}"
    )
    vault_cfg = config.get("vault", {}) if isinstance(config, Mapping) else {}
    raw_patterns = (
        vault_cfg.get("custom_patterns_file")
        if isinstance(vault_cfg, Mapping)
        else None
    )
    patterns_file: str | None = None
    if raw_patterns:
        pattern_path = Path(str(raw_patterns))
        if not pattern_path.is_absolute():
            pattern_path = path.parent / pattern_path
        patterns_file = str(pattern_path)
    vault = LocalTokenVault(
        repo_root=path.parent,
        include_repo_git_shas=False,
        include_lockfile_hashes=False,
        custom_patterns_file=patterns_file,
    )
    register_config_secrets(config, vault)
    runner = harness_runner or run_harness
    resolved_test_runner = test_runner or run_fixture_tests
    mode = "mock" if mock else "live"
    resolved_keep = bool(keep_workspaces)
    rows: list[dict[str, Any]] = []
    toolchain: OpencodeToolchain | None = None
    artifact_root: Path | None = None

    if mock:
        if resolved_keep:
            artifact_root = _prepare_artifact_root(
                output_dir, resolved_run_id
            )
        with tempfile.TemporaryDirectory(
            prefix="delta-bench-mock-seeds-"
        ) as seed_dir:
            outcomes, seeds = _run_mock_fixtures(
                resolved_scenarios,
                test_runner=resolved_test_runner,
                vault=vault,
                seed_root=Path(seed_dir) if artifact_root is not None else None,
            )
            for scenario in resolved_scenarios:
                outcome = outcomes[scenario]
                for harness in resolved_harnesses:
                    for run_index in range(1, resolved_runs + 1):
                        row = _base_row(
                            run_id=resolved_run_id,
                            harness=harness,
                            scenario=scenario,
                            run_index=run_index,
                            mode="mock",
                        )
                        _apply_usage(
                            row,
                            _mock_usage(
                                harness,
                                scenario,
                                run_index,
                                config=config,
                                model_id=resolved_model,
                            ),
                        )
                        _apply_test_outcome(row, outcome)
                        if not outcome.task_passed:
                            row["error"] = _redact_secret_text(
                                "mock reference fixture tests failed: "
                                + _tail(outcome.output_tail, 300),
                                vault,
                            )
                        if artifact_root is not None:
                            artifact = _save_run_artifacts(
                                artifact_root,
                                run_id=resolved_run_id,
                                scenario=scenario,
                                harness=harness,
                                run_index=run_index,
                                workspace=seeds[scenario],
                                outcome=None,
                                vault=vault,
                                move_workspace=False,
                            )
                            _attach_artifact_paths(row, artifact)
                        rows.append(row)
    else:
        _validate_live_preconditions()
        toolchain, resolved_tools = _prepare_live_toolchain(
            resolved_harnesses,
            tools_dir=tools_dir,
            opencode_bin=opencode_bin,
            npm_bin=npm_bin,
            toolchain_resolver=toolchain_resolver,
        )
        if resolved_keep:
            artifact_root = _prepare_artifact_root(
                output_dir, resolved_run_id
            )
        rows = _run_live_rows(
            resolved_scenarios,
            resolved_harnesses,
            runs=resolved_runs,
            run_id=resolved_run_id,
            config=config,
            model_id=resolved_model,
            timeout_sec=timeout_sec,
            toolchain=toolchain,
            tools_dir=resolved_tools,
            harness_runner=runner,
            test_runner=resolved_test_runner,
            vault=vault,
            artifact_root=artifact_root,
        )

    report = build_report(
        run_id=resolved_run_id,
        mode=mode,
        runs_per_cell=resolved_runs,
        scenarios=resolved_scenarios,
        harnesses=resolved_harnesses,
        rows=rows,
        config=config,
        model_id=resolved_model,
        extra_metadata=_metadata(
            config,
            resolved_model,
            resolved_role,
            mode=mode,
            toolchain=toolchain,
        ),
    )
    # Keep the report's gate evaluation consistent with the final metadata.
    gate = evaluate_gate(report)
    report["gate"] = gate
    report["gate_valid"] = bool(gate["gate_valid"])
    report["gate_passed"] = bool(gate["gate_passed"])
    report["gate_status"] = gate["status"]
    report["gate_blockers"] = list(gate["blockers"])
    report["artifacts"] = {
        "keep_workspaces": resolved_keep,
        "root": str(artifact_root) if artifact_root is not None else None,
        "runs": len(rows) if artifact_root is not None else 0,
    }
    return report


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Task 11 comparison benchmark: DeltaHarness vs OpenCode 2.6.4 "
            "plain vs OpenCode 2.6.4 + DCP 3.2.2."
        )
    )
    parser.add_argument(
        "--mock",
        action="store_true",
        help=(
            "Offline smoke run: apply reference solutions, run real fixture "
            "tests, never invoke live harnesses; gate_valid is always false."
        ),
    )
    parser.add_argument(
        "--runs",
        type=int,
        default=DEFAULT_RUNS,
        help="Runs per scenario/harness cell (default: 10; Gate requires 10).",
    )
    parser.add_argument(
        "--scenario",
        action="append",
        type=str.upper,
        choices=list(SCENARIOS),
        help="Scenario(s) to run (default: A, B, C, D).",
    )
    parser.add_argument(
        "--harness",
        action="append",
        choices=list(HARNESSES),
        help="Harness(es) to run (default: all three).",
    )
    parser.add_argument("--config", default=None, help="Path to harness.config.json.")
    parser.add_argument("--model", default=None, help="Model id override.")
    parser.add_argument(
        "--role", default="executor", choices=["executor", "planner"]
    )
    parser.add_argument("--run-id", default=None, help="Explicit run_id.")
    parser.add_argument(
        "--output-dir",
        default=None,
        help="Directory for JSON/CSV output (default: benchmarks/results).",
    )
    parser.add_argument(
        "--keep-workspaces",
        action="store_true",
        help=(
            "Persist each run's workspace, scrubbed harness stdout/stderr and "
            "DeltaHarness ledger export under <output-dir>/<run-id>/runs/."
        ),
    )
    parser.add_argument("--json-out", default=None, help="Explicit JSON output path.")
    parser.add_argument("--csv-out", default=None, help="Explicit CSV output path.")
    parser.add_argument(
        "--tools-dir",
        default=None,
        help="Cache/provision directory for pinned OpenCode 2.6.4 + DCP 3.2.2.",
    )
    parser.add_argument(
        "--opencode-bin",
        default=None,
        help="Explicit OpenCode binary (must report version 2.6.4).",
    )
    parser.add_argument("--npm-bin", default=None, help="Explicit npm executable.")
    parser.add_argument(
        "--timeout-sec",
        type=float,
        default=DEFAULT_TIMEOUT_SEC,
        help="Per-harness run timeout in seconds (default: 600).",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    try:
        report = run_benchmark(
            mock=bool(args.mock),
            config_path=args.config,
            model_id=args.model,
            role=args.role,
            run_id=args.run_id,
            runs=args.runs,
            scenarios=args.scenario,
            harnesses=args.harness,
            timeout_sec=args.timeout_sec,
            tools_dir=args.tools_dir,
            opencode_bin=args.opencode_bin,
            npm_bin=args.npm_bin,
            output_dir=args.output_dir,
            keep_workspaces=bool(args.keep_workspaces),
        )
        json_path, csv_path = export_report(
            report,
            output_dir=args.output_dir,
            json_path=args.json_out,
            csv_path=args.csv_out,
        )
    except Exception as exc:  # noqa: BLE001 - CLI boundary
        print(f"ERROR: {_redact_secret_text(str(exc))}", file=sys.stderr)
        return 1
    print(format_table(report))
    print(f"JSON: {json_path}")
    print(f"CSV: {csv_path}")
    if report.get("mode") == "mock":
        return (
            0
            if all(bool(row.get("task_passed")) for row in report.get("results", []))
            else 1
        )
    if not report.get("gate_passed"):
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
