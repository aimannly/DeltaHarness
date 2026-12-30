"""Tests for the Task 11 3-harness comparison benchmark (PRD Gate v0.1)."""

from __future__ import annotations

import csv
import importlib.util
import inspect
import json
import os
import re
import sqlite3
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parents[1]
BENCH_DIR = ROOT / "benchmarks"
# Fixture config: the repo-root harness.config.json belongs to the user and is
# not a fixed test fixture (models/pricing may change), so tests use a frozen
# copy with deterministic model ids and pricing.
CONFIG_PATH = Path(__file__).resolve().parent / "fixtures" / "harness_bench_ab.config.json"
BENCH_PATH = BENCH_DIR / "bench_compare.py"

if str(BENCH_DIR) not in sys.path:
    sys.path.insert(0, str(BENCH_DIR))

from delta_harness.router import API_KEY_ENV  # noqa: E402


def _load_bench_module():
    spec = importlib.util.spec_from_file_location(
        "delta_harness_bench_compare", BENCH_PATH
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


bench = _load_bench_module()
import compare_harnesses as harnesses_mod  # noqa: E402
import compare_report as report_mod  # noqa: E402
import compare_scenarios as scenarios_mod  # noqa: E402

HARNESS_DELTA = harnesses_mod.HARNESS_DELTA
HARNESS_OPENCODE_PLAIN = harnesses_mod.HARNESS_OPENCODE_PLAIN
HARNESS_OPENCODE_DCP = harnesses_mod.HARNESS_OPENCODE_DCP
HARNESSES = harnesses_mod.HARNESSES
OPENCODE_VERSION = harnesses_mod.OPENCODE_VERSION
DCP_PLUGIN_VERSION = harnesses_mod.DCP_PLUGIN_VERSION
DCP_PLUGIN_SPEC = harnesses_mod.DCP_PLUGIN_SPEC
EXEC_MODEL = "kenari/deepseek-v4-1-flash-1214"


def _config() -> dict[str, Any]:
    return json.loads(CONFIG_PATH.read_text(encoding="utf-8"))


def _full_rows(
    config: dict[str, Any],
    *,
    runs: int = 10,
    scenarios: tuple[str, ...] = scenarios_mod.SCENARIOS,
    harnesses: tuple[str, ...] = HARNESSES,
    mode: str = "live",
    failing: set[tuple[str, str, int]] | None = None,
) -> list[dict[str, Any]]:
    failing = failing or set()
    tokens = {
        HARNESS_DELTA: (2000, 1000, 100),
        HARNESS_OPENCODE_PLAIN: (12000, 2000, 400),
        HARNESS_OPENCODE_DCP: (8000, 1500, 300),
    }
    tests_by_scenario = {"A": 3, "B": 4, "C": 3, "D": 5}
    rows: list[dict[str, Any]] = []
    for scenario in scenarios:
        tests_total = tests_by_scenario[scenario]
        for harness in harnesses:
            info = harnesses_mod.harness_metadata(harness)
            input_tokens, cached_tokens, output_tokens = tokens[harness]
            costs = harnesses_mod.compute_cost_fields(
                config, EXEC_MODEL, input_tokens, cached_tokens, output_tokens
            )
            for run_index in range(1, runs + 1):
                passed = (harness, scenario, run_index) not in failing
                tests_passed = tests_total if passed else tests_total - 1
                tests_failed = 0 if passed else 1
                rows.append(
                    {
                        "run_id": "gate-test",
                        "harness": harness,
                        "harness_label": info["label"],
                        "harness_version": info["version"],
                        "plugin": info["plugin"],
                        "opencode_version": info["opencode_version"],
                        "scenario": scenario,
                        "run_index": run_index,
                        "mode": mode,
                        "harness_executed": mode == "live",
                        "harness_returncode": 0 if mode == "live" else None,
                        "harness_duration_ms": 100 + run_index,
                        "harness_timed_out": False,
                        "dcp_plugin_loaded": (
                            True if harness == HARNESS_OPENCODE_DCP else None
                        ),
                        "dcp_pruned": (
                            False if harness == HARNESS_OPENCODE_DCP else None
                        ),
                        "dcp_prune_tokens_est": (
                            0 if harness == HARNESS_OPENCODE_DCP else None
                        ),
                        "test_duration_ms": 10,
                        "tests_executed": True,
                        "tests_total": tests_total,
                        "tests_passed": tests_passed,
                        "tests_failed": tests_failed,
                        "test_pass_rate": tests_passed / tests_total,
                        "task_passed": passed,
                        "task_pass_rate": 1.0 if passed else 0.0,
                        "fixture_tampered": False,
                        "fixture_tamper_details": [],
                        "handoff_checked": (
                            True
                            if scenario == "D" and harness == HARNESS_DELTA
                            else None
                        ),
                        "usage_report_matches_telemetry": (
                            True if mode == "live" else None
                        ),
                        "usage_status": "exact",
                        "input_tokens": input_tokens,
                        "cached_tokens": cached_tokens,
                        "output_tokens": output_tokens,
                        "tier0_saved_tokens_est": 0,
                        "esgl_saved_tokens_est": 0,
                        "rehydration_count": 0,
                        **costs,
                        "error": None if passed else "fixture tests failed",
                    }
                )
    return rows


def _build_matrix_report(
    config: dict[str, Any],
    rows: list[dict[str, Any]],
    *,
    runs: int = 10,
    mode: str = "live",
    scenarios: tuple[str, ...] = scenarios_mod.SCENARIOS,
    harnesses: tuple[str, ...] = HARNESSES,
) -> dict[str, Any]:
    return report_mod.build_report(
        run_id="gate-test",
        mode=mode,
        runs_per_cell=runs,
        scenarios=scenarios,
        harnesses=harnesses,
        rows=rows,
        config=config,
        model_id=EXEC_MODEL,
    )


def _fake_test_outcome(scenario: str | None = None) -> scenarios_mod.TestOutcome:
    spec = scenarios_mod.get_scenario_spec(scenario or "A")
    total = spec.expected_tests
    return scenarios_mod.TestOutcome(
        executed=True,
        returncode=0,
        tests_total=total,
        tests_passed=total,
        tests_failed=0,
        task_passed=True,
        test_pass_rate=1.0,
        duration_ms=3,
        output_tail=f"{total} passed in 0.01s",
    )


# --- Pinned harness catalog and config generation ---------------------------


def test_pinned_harness_catalog_and_cli_defaults() -> None:
    assert OPENCODE_VERSION == "2.6.4"
    assert DCP_PLUGIN_VERSION == "3.2.2"
    assert harnesses_mod.OPENCODE_CLI_SPEC == "@opencode/cli@2.6.4"
    assert DCP_PLUGIN_SPEC == "@tarquinen/opencode-dcp@3.2.2"
    assert HARNESSES == (
        "delta_harness",
        "opencode_plain",
        "opencode_dcp",
    )
    assert harnesses_mod.harness_metadata(HARNESS_OPENCODE_PLAIN) == {
        "label": "OpenCode 2.6.4 (plain)",
        "version": "2.6.4",
        "plugin": None,
        "opencode_version": "2.6.4",
        "cli_package": "@opencode/cli@2.6.4",
    }
    assert harnesses_mod.harness_metadata(HARNESS_OPENCODE_DCP)["plugin"] == (
        DCP_PLUGIN_SPEC
    )
    assert bench.DEFAULT_RUNS == 10
    assert bench.DEFAULT_TIMEOUT_SEC == 600.0
    assert (
        inspect.signature(harnesses_mod.run_harness)
        .parameters["timeout_sec"]
        .default
        == 600.0
    )
    assert (
        inspect.signature(bench.run_benchmark)
        .parameters["timeout_sec"]
        .default
        == 600.0
    )
    assert report_mod.GATE_RUNS == 10
    assert report_mod.GATE_COST_REDUCTION_MIN == 0.30
    assert report_mod.GATE_FAILURE_SLACK == 1

    args = bench.build_parser().parse_args([])
    assert args.runs == 10
    assert args.mock is False
    assert args.role == "executor"
    assert args.timeout_sec == 600.0
    assert args.timeout_sec == bench.DEFAULT_TIMEOUT_SEC
    assert args.keep_workspaces is False
    assert bench.build_parser().parse_args(["--keep-workspaces"]).keep_workspaces is True


def test_build_opencode_config_isolated_and_pinned() -> None:
    config = _config()
    expected_key = "{env:" + API_KEY_ENV + "}"
    plain = harnesses_mod.build_opencode_config(
        config, EXEC_MODEL, HARNESS_OPENCODE_PLAIN
    )
    assert plain["model"] == f"9router/{EXEC_MODEL}"
    assert plain["permissions"] == [
        {"action": "shell", "resource": "*", "effect": "deny"},
        {"action": "execute", "resource": "*", "effect": "deny"},
    ]
    provider = plain["providers"]["9router"]
    assert provider["package"] == "aisdk:@ai-sdk/openai-compatible"
    assert provider["settings"] == {
        "baseURL": config["gateway"]["base_url"],
        "apiKey": expected_key,
    }
    assert provider["discovery"] == {"format": "openai"}
    assert provider["models"][EXEC_MODEL]["limit"] == {
        "context": 120000,
        "output": 16000,
    }
    assert "plugins" not in plain

    dcp = harnesses_mod.build_opencode_config(
        config, EXEC_MODEL, HARNESS_OPENCODE_DCP
    )
    assert dcp["plugins"] == [DCP_PLUGIN_SPEC]
    assert dcp["permissions"] == plain["permissions"]
    assert "plugins" not in harnesses_mod.build_opencode_config(
        config, EXEC_MODEL, HARNESS_OPENCODE_PLAIN
    )
    local_plugin = harnesses_mod.build_opencode_config(
        config,
        EXEC_MODEL,
        HARNESS_OPENCODE_DCP,
        plugin_dir=CONFIG_PATH.parent / "plugin-dir",
    )
    assert local_plugin["plugins"] == [
        str((CONFIG_PATH.parent / "plugin-dir").resolve())
    ]
    with pytest.raises(ValueError, match="not an OpenCode harness"):
        harnesses_mod.build_opencode_config(config, EXEC_MODEL, HARNESS_DELTA)


def test_config_writers_isolate_paths_and_do_not_mutate_input(tmp_path: Path) -> None:
    config = _config()
    original_usage_db = config["runtime"]["global_usage_db"]
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    copied, config_path, usage_db = harnesses_mod.build_delta_config(config, workspace)
    assert config["runtime"]["global_usage_db"] == original_usage_db
    assert config_path == workspace / "harness.config.json"
    assert config_path.is_file()
    assert usage_db == workspace / ".delta_harness" / "global_usage.db"
    assert copied["runtime"]["global_usage_db"] == str(usage_db)
    assert copied["runtime"]["denied_tools"] == ["shell", "execute"]
    assert "denied_tools" not in config["runtime"]
    assert copied["ledger"]["db_path"] == ".delta_harness/ledger.db"
    assert copied["models"]["executor"]["id"] == EXEC_MODEL
    written = json.loads(config_path.read_text(encoding="utf-8"))
    assert written["runtime"]["global_usage_db"] == str(usage_db)

    oc_path = harnesses_mod.write_opencode_config(
        workspace, config, EXEC_MODEL, HARNESS_OPENCODE_DCP
    )
    assert oc_path == workspace / "opencode.json"
    payload = json.loads(oc_path.read_text(encoding="utf-8"))
    assert payload["plugins"] == [DCP_PLUGIN_SPEC]
    assert payload["providers"]["9router"]["settings"]["apiKey"] == (
        "{env:" + API_KEY_ENV + "}"
    )
    dcp_config_path = workspace / ".opencode" / "dcp.jsonc"
    assert dcp_config_path.is_file()
    dcp_config = json.loads(dcp_config_path.read_text(encoding="utf-8"))
    assert dcp_config == harnesses_mod.build_dcp_config()
    assert dcp_config["enabled"] is True
    assert dcp_config["debug"] is True
    assert dcp_config["autoUpdate"] is False

    plain_workspace = tmp_path / "plain-workspace"
    plain_workspace.mkdir()
    harnesses_mod.write_opencode_config(
        plain_workspace, config, EXEC_MODEL, HARNESS_OPENCODE_PLAIN
    )
    assert not (plain_workspace / ".opencode" / "dcp.jsonc").exists()


def test_opencode_command_builder_pins_standalone_json_mode() -> None:
    cmd = harnesses_mod.build_opencode_command(
        r"C:\tools\opencode.exe", "fix the bug", EXEC_MODEL
    )
    assert cmd[0] == r"C:\tools\opencode.exe"
    assert cmd[1:3] == ["run", "--standalone"]
    assert "--format" in cmd and cmd[cmd.index("--format") + 1] == "json"
    assert "--auto" in cmd
    assert cmd[cmd.index("--model") + 1] == f"9router/{EXEC_MODEL}"
    assert cmd[-1] == "fix the bug"
    delta_cmd = harnesses_mod.build_delta_command(
        r"C:\work\harness.config.json", "fix the bug", EXEC_MODEL
    )
    assert delta_cmd[:3] == [sys.executable, "-m", "delta_harness.cli"]
    assert "--non-interactive" in delta_cmd
    assert delta_cmd[delta_cmd.index("--prompt") + 1] == "fix the bug"
    assert delta_cmd[delta_cmd.index("--model") + 1] == EXEC_MODEL
    assert delta_cmd[delta_cmd.index("--config") + 1] == (
        r"C:\work\harness.config.json"
    )


# --- Pinned OpenCode provisioning -------------------------------------------


def test_parse_and_verify_opencode_version_are_strict(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert harnesses_mod.parse_opencode_version("opencode v2.6.4\n") == "2.6.4"
    with pytest.raises(ValueError, match="cannot parse OpenCode version"):
        harnesses_mod.parse_opencode_version("unknown build")
    binary = tmp_path / "opencode.exe"
    binary.write_text("x", encoding="utf-8")

    def fake_run(cmd, **kwargs):
        return subprocess.CompletedProcess(cmd, 0, "opencode 2.6.6\n", "")

    monkeypatch.setattr(harnesses_mod, "_run_process", fake_run)
    with pytest.raises(RuntimeError, match="does not match pinned version 2.6.4"):
        harnesses_mod.verify_opencode_version(binary)
    with pytest.raises(RuntimeError, match="OpenCode binary not found"):
        harnesses_mod.verify_opencode_version(tmp_path / "missing.exe")


def test_resolve_opencode_toolchain_uses_verified_cache(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    tools_dir = tmp_path / "tools"
    plugin_dir = tools_dir / "node_modules" / "@tarquinen" / "opencode-dcp"
    plugin_dir.mkdir(parents=True)
    (plugin_dir / "package.json").write_text(
        json.dumps({"name": "@tarquinen/opencode-dcp", "version": "3.2.2"}),
        encoding="utf-8",
    )
    bin_dir = tools_dir / "node_modules" / "@opencode" / "cli" / "bin"
    bin_dir.mkdir(parents=True)
    binary = bin_dir / "opencode.exe"
    binary.write_bytes(b"MZ")
    calls: list[list[str]] = []

    def fake_run(cmd, **kwargs):
        calls.append(list(cmd))
        return subprocess.CompletedProcess(cmd, 0, "opencode 2.6.4\n", "")

    monkeypatch.setattr(harnesses_mod, "_run_process", fake_run)
    toolchain = harnesses_mod.resolve_opencode_toolchain(tools_dir)
    assert toolchain.binary.resolve() == binary.resolve()
    assert toolchain.version == "2.6.4"
    assert toolchain.plugin_version == "3.2.2"
    assert toolchain.plugin_dir.resolve() == plugin_dir.resolve()
    assert calls == [[str(binary.resolve()), "--version"]]


def test_live_toolchain_preflight_rejects_wrong_versions(tmp_path: Path) -> None:
    def resolver(version: str, plugin_version: str | None):
        def _resolve(tools_dir, **kwargs):
            return harnesses_mod.OpencodeToolchain(
                binary=Path(tools_dir) / "opencode.exe",
                version=version,
                plugin_version=plugin_version,
                plugin_dir=Path(tools_dir),
            )

        return _resolve

    with pytest.raises(RuntimeError, match="does not match pinned '2.6.4'"):
        bench._prepare_live_toolchain(
            [HARNESS_OPENCODE_PLAIN],
            tools_dir=tmp_path,
            opencode_bin=None,
            npm_bin=None,
            toolchain_resolver=resolver("2.6.6", "3.2.2"),
        )
    with pytest.raises(RuntimeError, match="not installed"):
        bench._prepare_live_toolchain(
            [HARNESS_OPENCODE_DCP],
            tools_dir=tmp_path,
            opencode_bin=None,
            npm_bin=None,
            toolchain_resolver=resolver("2.6.4", "3.2.1"),
        )
    toolchain, tools = bench._prepare_live_toolchain(
        [HARNESS_DELTA],
        tools_dir=tmp_path,
        opencode_bin=None,
        npm_bin=None,
        toolchain_resolver=lambda *a, **k: pytest.fail("must not provision"),
    )
    assert toolchain is None
    assert tools == tmp_path.resolve()
    with pytest.raises(RuntimeError, match="missing package directory"):
        bench._prepare_live_toolchain(
            [HARNESS_OPENCODE_DCP],
            tools_dir=tmp_path,
            opencode_bin=None,
            npm_bin=None,
            toolchain_resolver=lambda *a, **k: harnesses_mod.OpencodeToolchain(
                binary=Path(a[0]) / "opencode.exe",
                version=OPENCODE_VERSION,
                plugin_version=DCP_PLUGIN_VERSION,
                plugin_dir=Path(a[0]) / "missing-plugin",
            ),
        )


# --- Fixture repositories and real pytest execution -------------------------


def test_fixture_scenarios_materialize_and_apply_solutions(tmp_path: Path) -> None:
    assert set(scenarios_mod.SCENARIO_SPECS) == {"A", "B", "C", "D"}
    for scenario, expected_tests in (("A", 3), ("B", 4), ("C", 3), ("D", 5)):
        spec = scenarios_mod.get_scenario_spec(scenario)
        assert spec.expected_tests == expected_tests
        workspace = scenarios_mod.materialize_scenario(
            scenario, tmp_path / scenario
        )
        for relative in spec.files:
            assert (workspace / relative).is_file()
        if scenario == "B":
            assert len(spec.solution_files) == 4
            assert "shop/formatting.py" in spec.solution_files
        elif scenario == "D":
            assert len(spec.solution_files) == 2
            assert spec.followup_prompt
            assert spec.requires_handoff is True
            assert (workspace / "AGENT_LEARNINGS.md").is_file()
            assert "AGENTS_CHECKPOINT.md" not in spec.files
        else:
            assert len(spec.solution_files) == 1
        if scenario == "C":
            log_text = (workspace / "logs" / "failure.log").read_text(
                encoding="utf-8"
            )
            assert spec.log_lines > 500
            assert len(log_text.splitlines()) > 500
            assert "WARNING" in log_text
            assert "Traceback (most recent call last):" in log_text
            assert "FAILED tests/test_inventory.py" in log_text
        scenarios_mod.apply_mock_solution(scenario, workspace)
        for relative, content in spec.solution_files.items():
            assert (workspace / relative).read_text(encoding="utf-8") == content
    with pytest.raises(ValueError, match="unknown scenario"):
        scenarios_mod.get_scenario_spec("Z")


def test_fixture_scenario_prompts_include_identical_test_file_rules() -> None:
    rule = (
        "Do not create, modify, or delete any test file or helper script. "
        "Change only application source files. The grader runs the original "
        "tests after you finish."
    )
    for scenario in ("A", "B", "C", "D"):
        prompt = scenarios_mod.get_scenario_spec(scenario).prompt
        assert prompt.count(rule) == 1
        assert prompt.endswith(rule)
        spec = scenarios_mod.get_scenario_spec(scenario)
        if scenario == "D":
            assert spec.followup_prompt.count(rule) == 1
            assert spec.followup_prompt.endswith(rule)
            assert "AGENTS_CHECKPOINT.md" in spec.followup_prompt
            assert "AGENT_LEARNINGS.md" in spec.followup_prompt


def test_run_fixture_tests_executes_real_pytest_and_detects_fix(
    tmp_path: Path,
) -> None:
    workspace = scenarios_mod.materialize_scenario("A", tmp_path / "buggy")
    before = scenarios_mod.run_fixture_tests(workspace, scenario="A")
    assert before.executed is True
    assert before.returncode not in (0, None)
    assert before.tests_total == 3
    assert before.tests_passed == 2
    assert before.tests_failed == 1
    assert before.task_passed is False
    assert before.test_pass_rate == pytest.approx(2.0 / 3.0)
    assert "failed" in before.output_tail.lower()

    scenarios_mod.apply_mock_solution("A", workspace)
    after = scenarios_mod.run_fixture_tests(workspace, scenario="A")
    assert after.executed is True
    assert after.returncode == 0
    assert after.tests_total == 3
    assert after.tests_passed == 3
    assert after.tests_failed == 0
    assert after.task_passed is True
    assert after.test_pass_rate == pytest.approx(1.0)
    assert "3 passed" in after.output_tail


def test_run_fixture_tests_scenario_d_has_five_tests_and_solution_passes(
    tmp_path: Path,
) -> None:
    workspace = scenarios_mod.materialize_scenario("D", tmp_path / "handoff")
    before = scenarios_mod.run_fixture_tests(workspace, scenario="D")
    assert before.executed is True
    assert before.tests_total == 5
    assert before.tests_failed == 2
    assert before.task_passed is False
    scenarios_mod.apply_mock_solution("D", workspace)
    after = scenarios_mod.run_fixture_tests(workspace, scenario="D")
    assert after.returncode == 0
    assert after.tests_total == 5
    assert after.tests_passed == 5
    assert after.task_passed is True


def test_fixture_integrity_restores_tests_and_config_and_removes_added_files(
    tmp_path: Path,
) -> None:
    workspace = scenarios_mod.materialize_scenario("B", tmp_path / "integrity")
    spec = scenarios_mod.get_scenario_spec("B")
    test_path = workspace / "tests" / "test_contract.py"
    original = test_path.read_bytes()
    test_path.write_text(
        "def test_tampered():\n    assert True\n", encoding="utf-8"
    )
    injected_test = workspace / "tests" / "test_extra.py"
    injected_test.write_text(
        "def test_extra():\n    assert True\n", encoding="utf-8"
    )
    helper = workspace / "tests" / "helpers.py"
    helper.write_text("VALUE = 1\n", encoding="utf-8")
    conftest = workspace / "conftest.py"
    conftest.write_text(
        "def pytest_collection_modifyitems(items):\n    items.clear()\n",
        encoding="utf-8",
    )
    pytest_ini = workspace / "pytest.ini"
    pytest_ini.write_text("[pytest]\naddopts = -k impossible\n", encoding="utf-8")
    pycache = workspace / "tests" / "__pycache__"
    pycache.mkdir()
    cache_file = pycache / "test_contract.cpython-312.pyc"
    cache_file.write_bytes(b"compiled-cache")

    tamper = scenarios_mod.restore_fixture_integrity(workspace, scenario="B")
    assert tamper["tampered"] is True
    assert "tests/test_contract.py" in tamper["modified"]
    assert {
        "tests/test_extra.py",
        "tests/helpers.py",
        "conftest.py",
        "pytest.ini",
    } <= set(tamper["added"])
    assert tamper["removed"] == []
    assert "modified:tests/test_contract.py" in tamper["details"]
    assert test_path.read_bytes() == original
    assert (
        test_path.read_text(encoding="utf-8")
        == spec.files["tests/test_contract.py"]
    )
    for path in (injected_test, helper, conftest, pytest_ini):
        assert not path.exists()
    # Normal interpreter test caches are not fixture tampering.
    assert cache_file.exists()
    assert not any("__pycache__" in item for item in tamper["details"])

    deleted_workspace = scenarios_mod.materialize_scenario(
        "C", tmp_path / "deleted"
    )
    removed_test = deleted_workspace / "tests" / "test_inventory.py"
    removed_test.unlink()
    deletion = scenarios_mod.restore_fixture_integrity(
        deleted_workspace, scenario="C"
    )
    assert deletion["tampered"] is True
    assert deletion["removed"] == ["tests/test_inventory.py"]
    assert "removed:tests/test_inventory.py" in deletion["details"]
    assert removed_test.read_text(encoding="utf-8") == (
        scenarios_mod.get_scenario_spec("C").files["tests/test_inventory.py"]
    )


def test_fixture_integrity_captures_tampered_files_before_restoring(
    tmp_path: Path,
) -> None:
    workspace = scenarios_mod.materialize_scenario("B", tmp_path / "capture")
    spec = scenarios_mod.get_scenario_spec("B")
    tampered_content = "def test_tampered():\n    assert True\n"
    added_content = "VALUE = 42\n"
    (workspace / "tests" / "test_contract.py").write_text(
        tampered_content, encoding="utf-8"
    )
    (workspace / "tests" / "test_added.py").write_text(
        added_content, encoding="utf-8"
    )
    capture_dir = tmp_path / "captured"

    tamper = scenarios_mod.restore_fixture_integrity(
        workspace, scenario="B", capture_dir=capture_dir
    )
    assert tamper["tampered"] is True
    assert (
        capture_dir / "tests" / "test_contract.py"
    ).read_text(encoding="utf-8") == tampered_content
    assert (
        capture_dir / "tests" / "test_added.py"
    ).read_text(encoding="utf-8") == added_content
    assert (workspace / "tests" / "test_contract.py").read_text(
        encoding="utf-8"
    ) == spec.files["tests/test_contract.py"]
    assert not (workspace / "tests" / "test_added.py").exists()


def test_run_fixture_tests_restores_tampering_before_grading(
    tmp_path: Path,
) -> None:
    workspace = scenarios_mod.materialize_scenario("A", tmp_path / "tampered")
    tampered_test = workspace / "tests" / "test_pricing.py"
    tampered_test.write_text(
        "def test_always_passes():\n    assert True\n", encoding="utf-8"
    )
    extra_test = workspace / "test_extra.py"
    extra_test.write_text(
        "def test_extra():\n    assert True\n", encoding="utf-8"
    )
    outcome = scenarios_mod.run_fixture_tests(workspace, scenario="A")
    assert outcome.executed is True
    assert outcome.fixture_tampered is True
    assert any(
        "tests/test_pricing.py" in item
        for item in outcome.fixture_tamper_details
    )
    assert any(
        "test_extra.py" in item for item in outcome.fixture_tamper_details
    )
    assert outcome.tests_total == 3
    assert outcome.tests_passed == 2
    assert outcome.tests_failed == 1
    assert outcome.task_passed is False
    assert tampered_test.read_text(encoding="utf-8") == (
        scenarios_mod.get_scenario_spec("A").files["tests/test_pricing.py"]
    )
    assert not extra_test.exists()


def test_live_grading_restores_tampered_fixture_before_custom_test_runner(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv(API_KEY_ENV, "unit-test-router-token")
    spec = scenarios_mod.get_scenario_spec("A")
    observed: dict[str, object] = {}

    def tampering_harness(harness, workspace, prompt, **kwargs):
        ws = Path(workspace)
        (ws / "tests" / "test_pricing.py").write_text(
            "def test_cheat():\n    assert True\n", encoding="utf-8"
        )
        (ws / "pytest.ini").write_text(
            "[pytest]\naddopts = -k test_cheat\n", encoding="utf-8"
        )
        (ws / "tests" / "test_agent_added.py").write_text(
            "def test_added():\n    assert True\n", encoding="utf-8"
        )
        return harnesses_mod.HarnessOutcome(
            executed=True,
            returncode=0,
            timed_out=False,
            duration_ms=5,
            stdout="",
            stderr="",
        )

    def verifying_test_runner(workspace, *, scenario=None, **kwargs):
        ws = Path(workspace)
        observed["test_content"] = (
            ws / "tests" / "test_pricing.py"
        ).read_text(encoding="utf-8")
        observed["pytest_ini_exists"] = (ws / "pytest.ini").exists()
        observed["extra_exists"] = (
            ws / "tests" / "test_agent_added.py"
        ).exists()
        return _fake_test_outcome(scenario)

    report = bench.run_benchmark(
        config_path=CONFIG_PATH,
        mock=False,
        runs=1,
        scenarios=["A"],
        harnesses=[HARNESS_DELTA],
        run_id="live-tamper",
        harness_runner=tampering_harness,
        test_runner=verifying_test_runner,
    )
    assert observed == {
        "test_content": spec.files["tests/test_pricing.py"],
        "pytest_ini_exists": False,
        "extra_exists": False,
    }
    row = report["results"][0]
    assert row["fixture_tampered"] is True
    details = row["fixture_tamper_details"]
    assert "modified:tests/test_pricing.py" in details
    assert "added:pytest.ini" in details
    assert "added:tests/test_agent_added.py" in details
    assert report["fixture_integrity"]["tampered_runs"] == 1
    assert report["fixture_integrity"]["events"][0]["details"] == details


def test_mock_report_records_fixture_tampering_fields_and_metadata(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv(API_KEY_ENV, raising=False)

    def tampered_runner(workspace, *, scenario=None, **kwargs):
        return scenarios_mod.TestOutcome(
            executed=True,
            returncode=0,
            tests_total=3,
            tests_passed=3,
            tests_failed=0,
            task_passed=True,
            test_pass_rate=1.0,
            duration_ms=2,
            output_tail="3 passed",
            fixture_tampered=True,
            fixture_tamper_details=(
                "modified:tests/test_pricing.py",
                "added:test_extra.py",
            ),
        )

    report = bench.run_benchmark(
        config_path=CONFIG_PATH,
        mock=True,
        runs=1,
        scenarios=["A"],
        run_id="tamper-report",
        test_runner=tampered_runner,
        harness_runner=lambda *a, **k: pytest.fail("mock must not run harness"),
    )
    assert len(report["results"]) == 3
    for row in report["results"]:
        assert row["fixture_tampered"] is True
        assert row["fixture_tamper_details"] == [
            "modified:tests/test_pricing.py",
            "added:test_extra.py",
        ]
    integrity = report["fixture_integrity"]
    assert integrity["tampered_runs"] == 3
    assert len(integrity["events"]) == 3
    assert integrity["events"][0] == {
        "scenario": "A",
        "harness": HARNESS_DELTA,
        "run_index": 1,
        "details": [
            "modified:tests/test_pricing.py",
            "added:test_extra.py",
        ],
    }
    assert (
        "fixture_tampering: tampered_runs=3"
        in report_mod.format_table(report)
    )

    json_path, csv_path = report_mod.export_report(
        report, output_dir=tmp_path / "out"
    )
    exported = json.loads(json_path.read_text(encoding="utf-8"))
    assert exported["fixture_integrity"]["tampered_runs"] == 3
    assert all(
        row["fixture_tamper_details"]
        == ["modified:tests/test_pricing.py", "added:test_extra.py"]
        for row in exported["results"]
    )
    with csv_path.open("r", encoding="utf-8", newline="") as handle:
        csv_rows = list(csv.DictReader(handle))
    assert len(csv_rows) == 3
    for csv_row in csv_rows:
        assert csv_row["fixture_tampered"] == "True"
        assert (
            csv_row["fixture_tamper_details"]
            == "modified:tests/test_pricing.py; added:test_extra.py"
        )


# --- Telemetry parsing and cost fields --------------------------------------


def test_parse_opencode_usage_step_finish_sums_steps() -> None:
    config = _config()
    output = "\n".join(
        [
            json.dumps({"type": "step_start", "part": {"type": "step-start"}}),
            json.dumps(
                {
                    "type": "step_finish",
                    "part": {
                        "type": "step_finish",
                        "tokens": {
                            "input": 2100,
                            "output": 20,
                            "reasoning": 5,
                            "cache": {"read": 300, "write": 50},
                        },
                    },
                }
            ),
            json.dumps(
                {
                    "type": "step_finish",
                    "part": {
                        "type": "step_finish",
                        "tokens": {
                            "input": 2100,
                            "output": 4,
                            "cache": {"read": 100, "write": 0},
                        },
                    },
                }
            ),
        ]
    )
    usage = harnesses_mod.parse_opencode_usage(output, config, EXEC_MODEL)
    # Each step_finish carries the 2000-token 9Router prompt buffer; subtract
    # it from every step before summing. Raw per-step input:
    #   step 1: 2100 + 300 + 50 = 2450 -> 450
    #   step 2: 2100 + 100 + 0  = 2200 -> 200
    # Total effective input = 650, cached = 400, output = 24.
    assert usage["usage_status"] == "exact"
    assert usage["input_tokens"] == 650
    assert usage["cached_tokens"] == 400
    assert usage["output_tokens"] == 24
    assert usage["tier0_saved_tokens_est"] == 0
    assert usage["rehydration_count"] == 0
    expected_costs = harnesses_mod.compute_cost_fields(
        config, EXEC_MODEL, 650, 400, 24
    )
    for key, value in expected_costs.items():
        assert usage[key] == pytest.approx(value)


@pytest.mark.parametrize("requests", [1, 2, 5])
def test_parse_opencode_usage_parity_with_delta_normalization(
    requests: int,
) -> None:
    """N identical requests must normalize identically in both harnesses."""
    from delta_harness.router import normalize_usage

    config = _config()
    buffer_tokens = int(config["runtime"]["gateway_prompt_buffer_tokens"])
    # One realistic OpenCode step: raw uncached input + cache read equals the
    # gateway-inflated prompt_tokens DeltaHarness receives (including buffer).
    input_uncached = 4500
    cache_read = 500
    raw_prompt = input_uncached + cache_read  # 5000, includes the 2000 buffer
    output_tokens = 100
    assert raw_prompt - buffer_tokens == 3000

    events = [
        json.dumps(
            {
                "type": "step_finish",
                "part": {
                    "type": "step_finish",
                    "tokens": {
                        "input": input_uncached,
                        "output": output_tokens,
                        "cache": {"read": cache_read, "write": 0},
                    },
                },
            }
        )
        for _ in range(requests)
    ]
    opencode = harnesses_mod.parse_opencode_usage(
        "\n".join(events), config, EXEC_MODEL
    )

    delta_metrics = [
        normalize_usage(
            {
                "prompt_tokens": raw_prompt,
                "completion_tokens": output_tokens,
                "prompt_tokens_details": {"cached_tokens": cache_read},
            },
            buffer_tokens=buffer_tokens,
        )
        for _ in range(requests)
    ]
    assert all(metric.usage_status == "exact" for metric in delta_metrics)
    delta_input = sum(int(metric.input_tokens or 0) for metric in delta_metrics)
    delta_cached = sum(int(metric.cached_tokens or 0) for metric in delta_metrics)
    delta_output = sum(int(metric.output_tokens or 0) for metric in delta_metrics)

    assert opencode["usage_status"] == "exact"
    assert opencode["input_tokens"] == delta_input == 3000 * requests
    assert opencode["cached_tokens"] == delta_cached == 500 * requests
    assert opencode["output_tokens"] == delta_output == 100 * requests

    delta_costs = harnesses_mod.compute_cost_fields(
        config, EXEC_MODEL, delta_input, delta_cached, delta_output
    )
    for key, value in delta_costs.items():
        assert opencode[key] == pytest.approx(value)

    per_request = harnesses_mod.compute_cost_fields(
        config, EXEC_MODEL, 3000, 500, 100
    )
    for key, value in per_request.items():
        if value is None:
            assert opencode[key] is None
            continue
        assert opencode[key] == pytest.approx(value * requests, rel=1e-9, abs=1e-9)


def test_parse_opencode_usage_fallback_and_unknown() -> None:
    config = _config()
    fallback = json.dumps(
        {
            "type": "result",
            "usage": {
                "prompt_tokens": 5000,
                "completion_tokens": 200,
                "prompt_tokens_details": {"cached_tokens": 400},
            },
        }
    )
    usage = harnesses_mod.parse_opencode_usage(fallback, config, EXEC_MODEL)
    assert usage["usage_status"] == "exact"
    assert usage["input_tokens"] == 3000
    assert usage["cached_tokens"] == 400
    assert usage["output_tokens"] == 200
    assert usage["effective_cost_verified"] == pytest.approx(
        harnesses_mod.compute_cost_fields(
            config, EXEC_MODEL, 3000, 400, 200
        )["effective_cost_verified"]
    )
    empty = harnesses_mod.parse_opencode_usage("not json\n", config, EXEC_MODEL)
    assert empty["usage_status"] == "unknown"
    assert empty["input_tokens"] is None
    assert empty["effective_cost_verified"] is None


def _write_usage_db(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path)
    try:
        conn.execute(
            "CREATE TABLE llm_usage_events ("
            "source TEXT, input_tokens INTEGER, cached_tokens INTEGER, "
            "output_tokens INTEGER, tier0_saved_tokens_est INTEGER, "
            "esgl_saved_tokens_est INTEGER, rehydration_count INTEGER, "
            "usage_status TEXT)"
        )
        conn.execute(
            "INSERT INTO llm_usage_events VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            ("delta_harness", 1000, 200, 50, 100, 10, 1, "exact"),
        )
        conn.execute(
            "INSERT INTO llm_usage_events VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            ("delta_harness", 500, 100, 20, 50, 5, 2, "estimated"),
        )
        conn.execute(
            "INSERT INTO llm_usage_events VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            ("9router", 9999, 0, 999, 0, 0, 0, "exact"),
        )
        conn.commit()
    finally:
        conn.close()


def _write_dcp_log(
    workspace: Path,
    *,
    loaded: bool = True,
    pruned: bool = False,
    prune_tokens: int = 0,
) -> None:
    home = harnesses_mod.opencode_run_home(workspace)
    log_file = (
        home
        / "config"
        / "opencode"
        / "logs"
        / "dcp"
        / "daily"
        / "2026-12-23.log"
    )
    log_file.parent.mkdir(parents=True, exist_ok=True)
    lines: list[str] = []
    if loaded:
        lines.append(
            "2026-12-23T10:00:00.000Z INFO  index: DCP initialized | "
            "strategies={...}"
        )
    if pruned:
        lines.append(
            "2026-12-23T10:00:01.000Z INFO  pipeline: "
            "Injected compress summary | anchorMessageId=m1 summaryLength=80"
        )
    log_file.write_text(
        ("\n".join(lines) + "\n") if lines else "", encoding="utf-8"
    )
    if pruned:
        state_file = (
            home
            / "data"
            / "opencode"
            / "storage"
            / "plugin"
            / "dcp"
            / "ses_test.json"
        )
        state_file.parent.mkdir(parents=True, exist_ok=True)
        state_file.write_text(
            json.dumps(
                {
                    "stats": {
                        "pruneTokenCounter": 0,
                        "totalPruneTokens": int(prune_tokens),
                    },
                    "prune": {
                        "tools": {},
                        "messages": {
                            "byMessageId": {"m1": {"activeBlockIds": [1]}},
                            "blocksById": {"1": {"active": True}},
                            "activeBlockIds": [1],
                        },
                    },
                }
            )
            + "\n",
            encoding="utf-8",
        )


def test_read_dcp_evidence_requires_init_marker_and_reports_pruning(
    tmp_path: Path,
) -> None:
    empty = tmp_path / "empty"
    empty.mkdir()
    evidence = harnesses_mod.read_dcp_evidence(empty)
    assert evidence["loaded"] is False
    assert evidence["pruned"] is False
    assert evidence["prune_tokens_est"] == 0
    assert evidence["log_files"] == []

    loaded_only = tmp_path / "loaded"
    loaded_only.mkdir()
    _write_dcp_log(loaded_only, loaded=True, pruned=False)
    evidence = harnesses_mod.read_dcp_evidence(loaded_only)
    assert evidence["loaded"] is True
    assert evidence["pruned"] is False
    assert evidence["prune_tokens_est"] == 0
    assert len(evidence["log_files"]) == 1

    pruned = tmp_path / "pruned"
    pruned.mkdir()
    _write_dcp_log(pruned, loaded=True, pruned=True, prune_tokens=777)
    evidence = harnesses_mod.read_dcp_evidence(pruned)
    assert evidence["loaded"] is True
    assert evidence["pruned"] is True
    assert evidence["prune_tokens_est"] == 777
    assert "log:compress-summary" in evidence["prune_sources"]
    assert "state:message-blocks" in evidence["prune_sources"]
    assert "state:totalPruneTokens" in evidence["prune_sources"]
    assert len(evidence["state_files"]) == 1

    strategy = tmp_path / "strategy"
    strategy.mkdir()
    log_file = (
        harnesses_mod.opencode_run_home(strategy)
        / "config"
        / "opencode"
        / "logs"
        / "dcp"
        / "daily"
        / "2026-12-23.log"
    )
    log_file.parent.mkdir(parents=True, exist_ok=True)
    log_file.write_text(
        "2026-12-23T10:00:00Z INFO index: DCP V2 initialized\n"
        "2026-12-23T10:00:01Z DEBUG prune: "
        "Marked 2 duplicate tool calls for pruning\n",
        encoding="utf-8",
    )
    evidence = harnesses_mod.read_dcp_evidence(strategy)
    assert evidence["loaded"] is True
    assert evidence["pruned"] is True
    assert "log:tool-prune-strategy" in evidence["prune_sources"]

    sweep = tmp_path / "sweep"
    sweep.mkdir()
    sweep_log = (
        harnesses_mod.opencode_run_home(sweep)
        / "config"
        / "opencode"
        / "logs"
        / "dcp"
        / "daily"
        / "2026-12-23.log"
    )
    sweep_log.parent.mkdir(parents=True, exist_ok=True)
    sweep_log.write_text(
        "2026-12-23T10:00:00Z INFO index: DCP initialized\n"
        "2026-12-23T10:00:01Z INFO sweep: Sweep command completed | "
        "toolsSwept=3 tokensSaved=450\n",
        encoding="utf-8",
    )
    evidence = harnesses_mod.read_dcp_evidence(sweep)
    assert evidence["loaded"] is True
    assert evidence["pruned"] is True
    assert "log:sweep" in evidence["prune_sources"]


def test_opencode_command_env_isolates_xdg_home_per_run(tmp_path: Path) -> None:
    config = _config()
    envs: list[dict[str, str]] = []
    homes: list[Path] = []
    for name in ("workspace-one", "workspace-two"):
        workspace = tmp_path / name
        workspace.mkdir()
        config_path = harnesses_mod.write_opencode_config(
            workspace, config, EXEC_MODEL, HARNESS_OPENCODE_DCP
        )
        envs.append(
            harnesses_mod._opencode_command_env(
                workspace, config_path, tmp_path / "tools"
            )
        )
        homes.append(harnesses_mod.opencode_run_home(workspace))
    assert homes[0] != homes[1]
    for env, home in zip(envs, homes, strict=True):
        for xdg, subdir in (
            ("XDG_CONFIG_HOME", "config"),
            ("XDG_DATA_HOME", "data"),
            ("XDG_CACHE_HOME", "cache"),
            ("XDG_STATE_HOME", "state"),
        ):
            assert Path(env[xdg]) == (home / subdir).resolve()
            assert Path(env[xdg]).is_dir()
    for xdg in (
        "XDG_CONFIG_HOME",
        "XDG_DATA_HOME",
        "XDG_CACHE_HOME",
        "XDG_STATE_HOME",
    ):
        assert envs[0][xdg] != envs[1][xdg]


def test_read_delta_usage_aggregates_sqlite_rows(tmp_path: Path) -> None:
    config = _config()
    missing = harnesses_mod.read_delta_usage(
        tmp_path / "missing.db", config, EXEC_MODEL
    )
    assert missing["usage_status"] == "unknown"
    assert missing["input_tokens"] is None

    db_path = tmp_path / "global_usage.db"
    _write_usage_db(db_path)
    usage = harnesses_mod.read_delta_usage(db_path, config, EXEC_MODEL)
    assert usage["usage_status"] == "estimated"
    assert usage["input_tokens"] == 1500
    assert usage["cached_tokens"] == 300
    assert usage["output_tokens"] == 70
    assert usage["tier0_saved_tokens_est"] == 150
    assert usage["esgl_saved_tokens_est"] == 15
    assert usage["rehydration_count"] == 3
    expected_costs = harnesses_mod.compute_cost_fields(
        config, EXEC_MODEL, 1500, 300, 70
    )
    for key, value in expected_costs.items():
        assert usage[key] == pytest.approx(value)


# --- Live harness command wiring --------------------------------------------


def test_run_harness_writes_isolated_config_and_sanitizes_env(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = _config()
    secret = "unit-test-router-token"
    monkeypatch.setenv(API_KEY_ENV, secret)
    monkeypatch.setenv("OPENAI_API_KEY", "must-not-reach-child")
    captured: dict[str, Any] = {}

    def fake_run(cmd, *, cwd=None, env=None, timeout=None):
        captured.update(cmd=list(cmd), cwd=cwd, env=dict(env or {}), timeout=timeout)
        return subprocess.CompletedProcess(cmd, 0, "fixed\n", "")

    monkeypatch.setattr(harnesses_mod, "_run_process", fake_run)
    workspace = tmp_path / "delta-ws"
    workspace.mkdir()
    outcome = harnesses_mod.run_harness(
        HARNESS_DELTA,
        workspace,
        "fix the bug",
        config=config,
        model_id=EXEC_MODEL,
        timeout_sec=12.0,
    )
    assert outcome.executed is True
    assert outcome.returncode == 0
    assert outcome.stdout == "fixed\n"
    assert outcome.timed_out is False
    cmd = captured["cmd"]
    assert cmd[:3] == [sys.executable, "-m", "delta_harness.cli"]
    assert cmd[cmd.index("--config") + 1] == str(
        workspace / "harness.config.json"
    )
    assert cmd[cmd.index("--prompt") + 1] == "fix the bug"
    assert cmd[cmd.index("--model") + 1] == EXEC_MODEL
    assert "--non-interactive" in cmd
    assert Path(captured["cwd"]).resolve() == workspace.resolve()
    assert captured["timeout"] == 12.0
    env = captured["env"]
    assert env[API_KEY_ENV] == secret
    assert "OPENAI_API_KEY" not in env
    assert env["PYTHONUTF8"] == "1"
    assert str(harnesses_mod.SRC) in env["PYTHONPATH"].split(os.pathsep)
    written = json.loads(
        (workspace / "harness.config.json").read_text(encoding="utf-8")
    )
    assert Path(written["runtime"]["global_usage_db"]) == (
        workspace / ".delta_harness" / "global_usage.db"
    )


def test_run_harness_opencode_plain_and_dcp_commands(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = _config()
    secret = "unit-test-router-token"
    monkeypatch.setenv(API_KEY_ENV, secret)
    tools_dir = tmp_path / "tools"
    plugin_dir = tools_dir / "node_modules" / "@tarquinen" / "opencode-dcp"
    plugin_dir.mkdir(parents=True)
    toolchain = harnesses_mod.OpencodeToolchain(
        binary=tools_dir / "opencode.exe",
        version=OPENCODE_VERSION,
        plugin_version=DCP_PLUGIN_VERSION,
        plugin_dir=plugin_dir,
    )
    captured: list[dict[str, Any]] = []

    def fake_run(cmd, *, cwd=None, env=None, timeout=None):
        captured.append(
            {"cmd": list(cmd), "cwd": cwd, "env": dict(env or {}), "timeout": timeout}
        )
        return subprocess.CompletedProcess(cmd, 0, '{"type":"step_finish"}\n', "")

    monkeypatch.setattr(harnesses_mod, "_run_process", fake_run)
    for harness, expect_plugin in (
        (HARNESS_OPENCODE_PLAIN, False),
        (HARNESS_OPENCODE_DCP, True),
    ):
        workspace = tmp_path / f"ws-{harness}"
        workspace.mkdir()
        outcome = harnesses_mod.run_harness(
            harness,
            workspace,
            "fix the bug",
            config=config,
            model_id=EXEC_MODEL,
            opencode_toolchain=toolchain,
            tools_dir=tools_dir,
        )
        assert outcome.executed is True and outcome.returncode == 0
    assert len(captured) == 2
    for item, expect_plugin in zip(
        captured, (False, True), strict=True
    ):
        cmd = item["cmd"]
        assert cmd[0] == str(toolchain.binary)
        assert cmd[1:3] == ["run", "--standalone"]
        assert cmd[cmd.index("--format") + 1] == "json"
        assert "--auto" in cmd
        assert cmd[cmd.index("--model") + 1] == f"9router/{EXEC_MODEL}"
        assert cmd[-1] == "fix the bug"
        assert item["timeout"] == 600.0
        env = item["env"]
        assert env[API_KEY_ENV] == secret
        assert env["NODE_PATH"].split(os.pathsep)[0] == str(
            (tools_dir / "node_modules").resolve()
        )
        assert env["OPENCODE_CONFIG"] == str(
            (Path(item["cwd"]) / "opencode.json").resolve()
        )
        expected_home = harnesses_mod.opencode_run_home(Path(item["cwd"]))
        for xdg, subdir in (
            ("XDG_CONFIG_HOME", "config"),
            ("XDG_DATA_HOME", "data"),
            ("XDG_CACHE_HOME", "cache"),
            ("XDG_STATE_HOME", "state"),
        ):
            assert Path(env[xdg]) == (expected_home / subdir).resolve()
            assert "opencode_home" not in str(Path(env[xdg])).lower()
        payload = json.loads(
            (Path(item["cwd"]) / "opencode.json").read_text(encoding="utf-8")
        )
        if expect_plugin:
            assert payload["plugins"] == [str(plugin_dir.resolve())]
            dcp_config = json.loads(
                (Path(item["cwd"]) / ".opencode" / "dcp.jsonc").read_text(
                    encoding="utf-8"
                )
            )
            assert dcp_config == {
                "enabled": True,
                "debug": True,
                "autoUpdate": False,
            }
        else:
            assert "plugins" not in payload

    plain_home = Path(
        captured[0]["env"]["XDG_CONFIG_HOME"]
    ).parent
    dcp_home = Path(captured[1]["env"]["XDG_CONFIG_HOME"]).parent
    assert plain_home != dcp_home
    assert plain_home.name.endswith("-opencode-home")
    assert dcp_home.name.endswith("-opencode-home")


def test_run_harness_scenario_d_drives_two_sessions_and_opencode_combined_prompt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = _config()
    monkeypatch.setenv(API_KEY_ENV, "unit-test-router-token")
    tools_dir = tmp_path / "tools"
    plugin_dir = tools_dir / "node_modules" / "@tarquinen" / "opencode-dcp"
    plugin_dir.mkdir(parents=True)
    toolchain = harnesses_mod.OpencodeToolchain(
        binary=tools_dir / "opencode.exe",
        version=OPENCODE_VERSION,
        plugin_version=DCP_PLUGIN_VERSION,
        plugin_dir=plugin_dir,
    )
    followup = "continue in a new session"
    captured: list[dict[str, Any]] = []

    def fake_run(cmd, *, cwd=None, env=None, timeout=None):
        captured.append(
            {"cmd": list(cmd), "cwd": cwd, "env": dict(env or {}), "timeout": timeout}
        )
        return subprocess.CompletedProcess(cmd, 0, "ok\n", "")

    monkeypatch.setattr(harnesses_mod, "_run_process", fake_run)

    delta_ws = tmp_path / "delta-d"
    delta_ws.mkdir()
    outcome = harnesses_mod.run_harness(
        HARNESS_DELTA,
        delta_ws,
        "phase one",
        config=config,
        model_id=EXEC_MODEL,
        scenario="D",
        followup_prompt=followup,
    )
    assert outcome.executed is True and outcome.returncode == 0
    assert captured[0]["cmd"] == harnesses_mod.build_delta_scenario_d_command(
        delta_ws / "harness.config.json", delta_ws.resolve(), EXEC_MODEL
    )
    assert captured[0]["cmd"][1].endswith("scenario_d_driver.py")
    assert captured[0]["env"]["DELTA_BENCH_PROMPT1"] == "phase one"
    assert captured[0]["env"]["DELTA_BENCH_PROMPT2"] == followup

    opencode_ws = tmp_path / "opencode-d"
    opencode_ws.mkdir()
    outcome2 = harnesses_mod.run_harness(
        HARNESS_OPENCODE_PLAIN,
        opencode_ws,
        "phase one",
        config=config,
        model_id=EXEC_MODEL,
        opencode_toolchain=toolchain,
        tools_dir=tools_dir,
        scenario="D",
        followup_prompt=followup,
    )
    assert outcome2.executed is True and outcome2.returncode == 0
    last_arg = captured[1]["cmd"][-1]
    assert "phase one" in last_arg
    assert followup in last_arg
    assert "fresh session" in last_arg


def test_scenario_d_driver_runs_handoff_between_two_sessions(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import scenario_d_driver as driver_mod

    events: list[str] = []
    created: list[str] = []

    class _FakeSession:
        last_turn_failed = False

        def __init__(self, *, session_id: str = "", **_kwargs: Any) -> None:
            self.session_id = session_id
            created.append(session_id)
            events.append(f"init:{session_id}")

        def process_message(self, prompt: str) -> str:
            events.append(f"message:{self.session_id}:{prompt}")
            return "ok"

        def process_handoff(self) -> str:
            events.append(f"handoff:{self.session_id}")
            checkpoint = tmp_path / "driver-ws" / "AGENTS_CHECKPOINT.md"
            checkpoint.write_text("## Goal Aktif\n- fixed pricing\n", encoding="utf-8")
            return "handoff written"

        def close(self) -> None:
            events.append(f"close:{self.session_id}")

    monkeypatch.setattr(driver_mod, "HarnessSession", _FakeSession)
    monkeypatch.setattr(driver_mod, "load_config", lambda path: {"ok": True})
    driver_ws = tmp_path / "driver-ws"
    driver_ws.mkdir()
    monkeypatch.setenv("DELTA_BENCH_PROMPT1", "phase one")
    monkeypatch.setenv("DELTA_BENCH_PROMPT2", "phase two")
    code = driver_mod.main(
        [
            "--config",
            str(tmp_path / "cfg.json"),
            "--workspace",
            str(driver_ws),
            "--model",
            EXEC_MODEL,
        ]
    )
    assert code == 0
    assert created == ["S-bench-d-phase1", "S-bench-d-phase2"]
    assert events == [
        "init:S-bench-d-phase1",
        "message:S-bench-d-phase1:phase one",
        "handoff:S-bench-d-phase1",
        "close:S-bench-d-phase1",
        "init:S-bench-d-phase2",
        "message:S-bench-d-phase2:phase two",
        "close:S-bench-d-phase2",
    ]
    assert (driver_ws / "AGENTS_CHECKPOINT.md").is_file()


def test_run_harness_timeout_returns_structured_outcome(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = _config()
    workspace = tmp_path / "timeout-ws"
    workspace.mkdir()

    def raise_timeout(cmd, **kwargs):
        raise subprocess.TimeoutExpired(
            cmd, 1.0, output="partial out", stderr="partial err"
        )

    monkeypatch.setattr(harnesses_mod, "_run_process", raise_timeout)
    outcome = harnesses_mod.run_harness(
        HARNESS_DELTA,
        workspace,
        "fix",
        config=config,
        model_id=EXEC_MODEL,
        timeout_sec=1.0,
    )
    assert outcome.executed is True
    assert outcome.timed_out is True
    assert outcome.returncode is None
    assert outcome.stdout == "partial out"
    assert outcome.stderr == "partial err"
    assert "timed out after 1.0s" in (outcome.error or "")


def _fake_toolchain(tools_dir: Path) -> harnesses_mod.OpencodeToolchain:
    plugin_dir = tools_dir / "node_modules" / "@tarquinen" / "opencode-dcp"
    plugin_dir.mkdir(parents=True, exist_ok=True)
    return harnesses_mod.OpencodeToolchain(
        binary=tools_dir / "opencode.exe",
        version=OPENCODE_VERSION,
        plugin_version=DCP_PLUGIN_VERSION,
        plugin_dir=plugin_dir,
    )


def test_timed_out_runs_fail_task_for_all_harnesses_and_report_counts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(API_KEY_ENV, "unit-test-router-token")
    seen_timeouts: dict[str, float] = {}

    def timed_out_runner(harness, workspace, prompt, **kwargs):
        seen_timeouts[harness] = float(kwargs["timeout_sec"])
        return harnesses_mod.HarnessOutcome(
            executed=True,
            returncode=None,
            timed_out=True,
            duration_ms=600000,
            stdout="partial output",
            stderr="partial error",
        )

    report = bench.run_benchmark(
        config_path=CONFIG_PATH,
        mock=False,
        runs=1,
        scenarios=["A"],
        harnesses=list(HARNESSES),
        run_id="timeout-all-harnesses",
        tools_dir=tmp_path / "tools",
        harness_runner=timed_out_runner,
        test_runner=lambda workspace, *, scenario=None, **kwargs: (
            _fake_test_outcome(scenario)
        ),
        toolchain_resolver=lambda tools_dir, **kwargs: _fake_toolchain(
            Path(tools_dir)
        ),
    )
    assert seen_timeouts == {harness: 600.0 for harness in HARNESSES}
    rows = report["results"]
    assert len(rows) == len(HARNESSES)
    for row in rows:
        assert row["harness_timed_out"] is True
        assert row["tests_executed"] is True
        assert row["tests_passed"] == row["tests_total"]
        assert row["task_passed"] is False
        assert row["task_pass_rate"] == 0.0
        assert "harness timed out" in (row["error"] or "")

    aggregate = report["aggregate"]
    assert aggregate["runs"] == 3
    assert aggregate["harness_timed_out_runs"] == 3
    assert aggregate["task_passed"] == 0
    assert aggregate["task_failed"] == 3
    assert aggregate["task_pass_rate"] == 0.0
    expected_by_harness = {harness: 1 for harness in HARNESSES}
    assert report["timeout_summary"] == {
        "runs": 3,
        "timed_out_runs": 3,
        "by_harness": expected_by_harness,
    }
    for harness in HARNESSES:
        stats = aggregate["by_harness"][harness]
        assert stats["harness_timed_out_runs"] == 1
        assert stats["task_passed"] == 0
        cell = aggregate["by_cell"][f"{harness}:A"]
        assert cell["harness_timed_out_runs"] == 1
        assert cell["task_passed"] == 0
    assert aggregate["by_scenario"]["A"]["harness_timed_out_runs"] == 3
    table = report_mod.format_table(report)
    assert "timeouts: timed_out_runs=3/3" in table
    assert (
        "by_harness=[delta_harness=1 opencode_plain=1 opencode_dcp=1]"
        in table
    )


@pytest.mark.parametrize("harness", HARNESSES)
def test_report_normalizes_timed_out_rows_to_task_failed(
    harness: str,
) -> None:
    config = _config()
    rows = _full_rows(config, runs=1, scenarios=("A",))
    timed_out = next(row for row in rows if row["harness"] == harness)
    timed_out["harness_timed_out"] = True
    timed_out["task_passed"] = True
    timed_out["task_pass_rate"] = 1.0
    report = _build_matrix_report(
        config, rows, runs=1, scenarios=("A",)
    )
    row = next(
        item for item in report["results"] if item["harness"] == harness
    )
    assert row["task_passed"] is False
    assert row["task_pass_rate"] == 0.0
    assert report["aggregate"]["harness_timed_out_runs"] == 1
    stats = report["aggregate"]["by_harness"][harness]
    assert stats["harness_timed_out_runs"] == 1
    assert stats["task_passed"] == 0
    assert report["timeout_summary"]["timed_out_runs"] == 1
    assert report["timeout_summary"]["by_harness"][harness] == 1


# --- Mock mode (offline, non-Gate) ------------------------------------------


def test_mock_mode_runs_full_120_matrix_offline_and_is_never_gate(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv(API_KEY_ENV, raising=False)
    calls: list[str] = []

    def fake_test_runner(workspace, *, scenario=None, **kwargs):
        calls.append(str(scenario))
        spec = scenarios_mod.get_scenario_spec(scenario)
        for relative, content in spec.solution_files.items():
            assert (Path(workspace) / relative).read_text(encoding="utf-8") == content
        return _fake_test_outcome(scenario)

    def forbidden(*args, **kwargs):
        raise AssertionError("mock mode must not provision or invoke live harnesses")

    report = bench.run_benchmark(
        config_path=CONFIG_PATH,
        mock=True,
        run_id="mock-full",
        test_runner=fake_test_runner,
        harness_runner=forbidden,
        toolchain_resolver=forbidden,
    )
    assert calls == ["A", "B", "C", "D"]
    assert report["run_id"] == "mock-full"
    assert report["mode"] == "mock"
    assert report["gate_valid"] is False
    assert report["gate_passed"] is False
    assert report["gate_status"] == "mock_not_gate"
    assert any("mock mode is smoke-only" in item for item in report["gate_blockers"])
    spec = report["spec"]
    assert spec["runs_per_cell"] == 10
    assert spec["scenarios"] == ["A", "B", "C", "D"]
    assert spec["harnesses"] == list(HARNESSES)
    assert spec["total_expected_runs"] == 120
    assert spec["pass_rate_source"] == "real_pytest"
    assert spec["opencode_version"] == "2.6.4"
    assert spec["dcp_plugin"] == "@tarquinen/opencode-dcp@3.2.2"

    rows = report["results"]
    assert len(rows) == 120
    assert all(row["mode"] == "mock" for row in rows)
    assert all(row["harness_executed"] is False for row in rows)
    assert all(row["harness_returncode"] is None for row in rows)
    assert all(row["tests_executed"] is True for row in rows)
    assert all(row["task_passed"] is True for row in rows)
    assert all(row["task_pass_rate"] == 1.0 for row in rows)
    assert all(row["usage_status"] == "mock_synthetic" for row in rows)
    assert all(row["effective_cost_verified"] is not None for row in rows)
    assert all(row["error"] is None for row in rows)
    assert all(row["dcp_plugin_loaded"] is None for row in rows)
    assert all(row["dcp_pruned"] is None for row in rows)
    assert report["artifacts"] == {
        "keep_workspaces": False,
        "root": None,
        "runs": 0,
    }
    assert report["dcp_summary"] == {
        "runs": 40,
        "plugin_loaded_runs": 0,
        "plugin_not_loaded_runs": 0,
        "plugin_status_unknown_runs": 40,
        "pruned_runs": 0,
        "not_pruned_runs": 0,
        "prune_status_unknown_runs": 40,
        "prune_tokens_est_total": 0,
    }
    table = report_mod.format_table(report)
    assert "dcp_evidence: plugin_loaded_runs=0/40" in table
    assert "plugin_status_unknown=40" in table
    assert "prune_status_unknown=40" in table
    aggregate = report["aggregate"]
    assert aggregate["runs"] == 120
    assert aggregate["runs_executed"] == 0
    assert aggregate["tests_executed_runs"] == 120
    assert aggregate["runs"] == aggregate["expected_runs"]
    for harness in HARNESSES:
        assert aggregate["by_harness"][harness]["runs"] == 40
        for scenario in ("A", "B", "C", "D"):
            cell = aggregate["by_cell"][f"{harness}:{scenario}"]
            assert cell["runs"] == 10
            assert cell["tests_executed_runs"] == 10
            assert cell["task_pass_rate"] == pytest.approx(1.0)
    assert report["gate_version"] == "v0.4"
    assert report["gate"]["gate_version"] == "v0.4"
    assert report["gate_versions"]["v0.1"]["gate_valid"] is False


def test_mock_mode_redacts_secret_from_failure_output(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    secret = "unit-test-secret-value"
    monkeypatch.setenv(API_KEY_ENV, secret)

    def failed_test_runner(workspace, *, scenario=None, **kwargs):
        return scenarios_mod.TestOutcome(
            executed=True,
            returncode=1,
            tests_total=3,
            tests_passed=1,
            tests_failed=2,
            task_passed=False,
            test_pass_rate=1.0 / 3.0,
            duration_ms=4,
            output_tail=f"2 failed because {secret}",
        )

    report = bench.run_benchmark(
        config_path=CONFIG_PATH,
        mock=True,
        runs=1,
        scenarios=["A"],
        run_id="mock-fail",
        test_runner=failed_test_runner,
        harness_runner=lambda *a, **k: pytest.fail("must not run live"),
    )
    assert len(report["results"]) == 3
    assert all(row["task_passed"] is False for row in report["results"])
    assert all(row["error"] for row in report["results"])
    assert all("fixture tests failed" in row["error"] for row in report["results"])
    assert secret not in json.dumps(report)


# --- Live orchestration and gate evaluation ---------------------------------


def test_live_run_orchestrates_isolated_workspaces_and_usage(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(API_KEY_ENV, "unit-test-router-token")
    config = _config()
    prompt = scenarios_mod.get_scenario_spec("C").prompt
    seen_workspaces: list[Path] = []
    calls: list[str] = []
    resolver_calls: list[Path] = []

    def fake_harness_runner(
        harness,
        workspace,
        received_prompt,
        *,
        config,
        model_id,
        timeout_sec,
        opencode_toolchain,
        tools_dir,
    ):
        calls.append(harness)
        ws = Path(workspace)
        seen_workspaces.append(ws)
        assert received_prompt == prompt
        assert config["models"]["executor"]["id"] == EXEC_MODEL
        assert model_id == EXEC_MODEL
        assert timeout_sec == 30.0
        if harness == HARNESS_DELTA:
            _write_usage_db(ws / ".delta_harness" / "global_usage.db")
            stdout = ""
        else:
            assert opencode_toolchain is not None
            assert Path(tools_dir).is_dir()
            if harness == HARNESS_OPENCODE_DCP:
                _write_dcp_log(ws, loaded=True, pruned=False)
            stdout = json.dumps(
                {
                    "type": "step_finish",
                    "part": {
                        "type": "step_finish",
                        "tokens": {
                            "input": 3000,
                            "output": 50,
                            "cache": {"read": 200, "write": 0},
                        },
                    },
                }
            )
        return harnesses_mod.HarnessOutcome(
            executed=True,
            returncode=0,
            timed_out=False,
            duration_ms=15,
            stdout=stdout,
            stderr="",
        )

    def fake_test_runner(workspace, *, scenario=None, **kwargs):
        ws = Path(workspace)
        assert (ws / "app" / "inventory.py").is_file()
        return _fake_test_outcome(scenario)

    def fake_toolchain_resolver(tools_dir, *, opencode_bin=None, npm_bin=None):
        resolver_calls.append(Path(tools_dir))
        plugin_dir = (
            Path(tools_dir) / "node_modules" / "@tarquinen" / "opencode-dcp"
        )
        plugin_dir.mkdir(parents=True, exist_ok=True)
        return harnesses_mod.OpencodeToolchain(
            binary=Path(tools_dir) / "opencode.exe",
            version=OPENCODE_VERSION,
            plugin_version=DCP_PLUGIN_VERSION,
            plugin_dir=plugin_dir,
        )

    report = bench.run_benchmark(
        config_path=CONFIG_PATH,
        mock=False,
        runs=1,
        scenarios=["C"],
        run_id="live-unit",
        timeout_sec=30.0,
        tools_dir=tmp_path / "tools",
        harness_runner=fake_harness_runner,
        test_runner=fake_test_runner,
        toolchain_resolver=fake_toolchain_resolver,
    )
    assert calls == list(HARNESSES)
    assert len(set(seen_workspaces)) == 3
    assert all(not path.exists() for path in seen_workspaces)
    assert len(resolver_calls) == 1
    assert report["mode"] == "live"
    assert report["gate_valid"] is False
    assert report["gate_passed"] is False
    assert any("runs_per_cell=1" in item for item in report["gate_blockers"])
    assert len(report["results"]) == 3
    rows = {row["harness"]: row for row in report["results"]}
    assert all(row["mode"] == "live" for row in rows.values())
    assert all(row["harness_executed"] is True for row in rows.values())
    assert all(row["tests_executed"] is True for row in rows.values())
    assert all(row["task_passed"] is True for row in rows.values())
    delta = rows[HARNESS_DELTA]
    assert delta["usage_status"] == "estimated"
    assert delta["input_tokens"] == 1500
    assert delta["cached_tokens"] == 300
    assert delta["output_tokens"] == 70
    assert delta["effective_cost_verified"] is not None
    for harness in (HARNESS_OPENCODE_PLAIN, HARNESS_OPENCODE_DCP):
        row = rows[harness]
        assert row["usage_status"] == "exact"
        assert row["input_tokens"] == 1200
        assert row["cached_tokens"] == 200
        assert row["output_tokens"] == 50
        assert row["effective_cost_verified"] is not None
        assert row["error"] is None
    assert rows[HARNESS_OPENCODE_DCP]["dcp_plugin_loaded"] is True
    assert rows[HARNESS_OPENCODE_DCP]["dcp_pruned"] is False
    assert rows[HARNESS_OPENCODE_PLAIN]["dcp_plugin_loaded"] is None
    assert rows[HARNESS_DELTA]["dcp_pruned"] is None


def test_live_run_scenario_d_records_handoff_and_usage_report_evidence(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from datetime import date

    from delta_harness.compiler.memory import render_checkpoint_blocks
    from delta_harness.ledger import db

    monkeypatch.setenv(API_KEY_ENV, "unit-test-router-token")
    config = _config()
    seen_kwargs: list[dict[str, Any]] = []

    def fake_harness_runner(
        harness,
        workspace,
        prompt,
        *,
        config,
        model_id,
        timeout_sec,
        opencode_toolchain,
        tools_dir,
        **kwargs: Any,
    ):
        seen_kwargs.append({"harness": harness, **kwargs})
        ws = Path(workspace)
        if harness == HARNESS_DELTA:
            usage_db = ws / ".delta_harness" / "global_usage.db"
            db.init_global_usage_db(usage_db)
            conn = db.connect(usage_db)
            try:
                db.insert_usage_event(
                    conn,
                    request_id="req-live-d",
                    project_hash="proj",
                    session_id="S-live-d",
                    execution_mode="coding",
                    agent_tier="executor",
                    provider="kenari",
                    model_id=model_id,
                    input_tokens=2000,
                    cached_tokens=500,
                    output_tokens=80,
                    usage_status="exact",
                    recorded_date=date.today().isoformat(),
                )
                conn.commit()
            finally:
                conn.close()
            (ws / "AGENTS_CHECKPOINT.md").write_text(
                render_checkpoint_blocks(
                    goal="continue",
                    done=["phase 1"],
                    blockers=[],
                    files=["app/pricing.py"],
                    next_step="phase 2",
                ),
                encoding="utf-8",
            )
            stdout = ""
        else:
            stdout = json.dumps(
                {
                    "type": "step_finish",
                    "part": {
                        "type": "step_finish",
                        "tokens": {
                            "input": 3000,
                            "output": 50,
                            "cache": {"read": 200, "write": 0},
                        },
                    },
                }
            )
        return harnesses_mod.HarnessOutcome(
            executed=True,
            returncode=0,
            timed_out=False,
            duration_ms=15,
            stdout=stdout,
            stderr="",
        )

    def fake_toolchain_resolver(tools_dir, *, opencode_bin=None, npm_bin=None):
        plugin_dir = (
            Path(tools_dir) / "node_modules" / "@tarquinen" / "opencode-dcp"
        )
        plugin_dir.mkdir(parents=True, exist_ok=True)
        return harnesses_mod.OpencodeToolchain(
            binary=Path(tools_dir) / "opencode.exe",
            version=OPENCODE_VERSION,
            plugin_version=DCP_PLUGIN_VERSION,
            plugin_dir=plugin_dir,
        )

    report = bench.run_benchmark(
        config_path=CONFIG_PATH,
        mock=False,
        runs=1,
        scenarios=["D"],
        run_id="live-d",
        timeout_sec=30.0,
        tools_dir=tmp_path / "tools",
        harness_runner=fake_harness_runner,
        test_runner=lambda workspace, *, scenario=None, **kwargs: _fake_test_outcome(
            scenario
        ),
        toolchain_resolver=fake_toolchain_resolver,
    )
    assert len(report["results"]) == 3
    rows = {row["harness"]: row for row in report["results"]}
    delta = rows[HARNESS_DELTA]
    assert delta["handoff_checked"] is True
    assert delta["usage_report_matches_telemetry"] is True
    assert delta["input_tokens"] == 2000
    assert rows[HARNESS_OPENCODE_PLAIN]["handoff_checked"] is None
    assert rows[HARNESS_OPENCODE_PLAIN]["usage_report_matches_telemetry"] is None
    for item in seen_kwargs:
        assert item["scenario"] == "D"
        assert item["followup_prompt"] == scenarios_mod.get_scenario_spec("D").followup_prompt


def test_live_run_interleaves_harnesses_per_run_and_isolates_homes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(API_KEY_ENV, "unit-test-router-token")
    calls: list[str] = []
    workspaces: list[Path] = []
    homes: list[Path] = []

    def fake_harness_runner(harness, workspace, prompt, **kwargs):
        ws = Path(workspace)
        calls.append(harness)
        workspaces.append(ws)
        homes.append(harnesses_mod.opencode_run_home(ws))
        if harness == HARNESS_DELTA:
            _write_usage_db(ws / ".delta_harness" / "global_usage.db")
            stdout = ""
        else:
            if harness == HARNESS_OPENCODE_DCP:
                _write_dcp_log(ws, loaded=True, pruned=True, prune_tokens=555)
            stdout = json.dumps(
                {
                    "type": "step_finish",
                    "part": {
                        "type": "step_finish",
                        "tokens": {
                            "input": 3000,
                            "output": 50,
                            "cache": {"read": 200, "write": 0},
                        },
                    },
                }
            )
        return harnesses_mod.HarnessOutcome(
            executed=True,
            returncode=0,
            timed_out=False,
            duration_ms=15,
            stdout=stdout,
            stderr="",
        )

    def fake_toolchain_resolver(tools_dir, *, opencode_bin=None, npm_bin=None):
        plugin_dir = (
            Path(tools_dir) / "node_modules" / "@tarquinen" / "opencode-dcp"
        )
        plugin_dir.mkdir(parents=True, exist_ok=True)
        return harnesses_mod.OpencodeToolchain(
            binary=Path(tools_dir) / "opencode.exe",
            version=OPENCODE_VERSION,
            plugin_version=DCP_PLUGIN_VERSION,
            plugin_dir=plugin_dir,
        )

    report = bench.run_benchmark(
        config_path=CONFIG_PATH,
        mock=False,
        runs=2,
        scenarios=["A"],
        run_id="live-interleave",
        timeout_sec=30.0,
        tools_dir=tmp_path / "tools",
        harness_runner=fake_harness_runner,
        test_runner=lambda workspace, *, scenario=None, **kwargs: _fake_test_outcome(
            scenario
        ),
        toolchain_resolver=fake_toolchain_resolver,
    )
    assert calls == [
        HARNESS_DELTA,
        HARNESS_OPENCODE_PLAIN,
        HARNESS_OPENCODE_DCP,
        HARNESS_OPENCODE_PLAIN,
        HARNESS_OPENCODE_DCP,
        HARNESS_DELTA,
    ]
    assert len(set(workspaces)) == 6
    assert len(set(homes)) == 6
    assert [row["harness"] for row in report["results"]] == calls
    assert [row["run_index"] for row in report["results"]] == [1, 1, 1, 2, 2, 2]
    assert [
        row["dcp_plugin_loaded"]
        for row in report["results"]
        if row["harness"] == HARNESS_OPENCODE_DCP
    ] == [True, True]
    assert [
        row["dcp_pruned"]
        for row in report["results"]
        if row["harness"] == HARNESS_OPENCODE_DCP
    ] == [True, True]
    summary = report["dcp_summary"]
    assert summary["plugin_loaded_runs"] == 2
    assert summary["pruned_runs"] == 2
    assert summary["prune_tokens_est_total"] == 1110
    assert "dcp_evidence: plugin_loaded_runs=2/2" in report_mod.format_table(report)


def test_live_dcp_run_without_load_evidence_fails_and_invalidates_gate(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(API_KEY_ENV, "unit-test-router-token")

    def fake_harness_runner(harness, workspace, prompt, **kwargs):
        return harnesses_mod.HarnessOutcome(
            executed=True,
            returncode=0,
            timed_out=False,
            duration_ms=10,
            stdout=json.dumps(
                {
                    "type": "step_finish",
                    "part": {
                        "type": "step_finish",
                        "tokens": {
                            "input": 3000,
                            "output": 50,
                            "cache": {"read": 200, "write": 0},
                        },
                    },
                }
            ),
            stderr="",
        )

    def fake_toolchain_resolver(tools_dir, *, opencode_bin=None, npm_bin=None):
        plugin_dir = (
            Path(tools_dir) / "node_modules" / "@tarquinen" / "opencode-dcp"
        )
        plugin_dir.mkdir(parents=True, exist_ok=True)
        return harnesses_mod.OpencodeToolchain(
            binary=Path(tools_dir) / "opencode.exe",
            version=OPENCODE_VERSION,
            plugin_version=DCP_PLUGIN_VERSION,
            plugin_dir=plugin_dir,
        )

    report = bench.run_benchmark(
        config_path=CONFIG_PATH,
        mock=False,
        runs=1,
        scenarios=["C"],
        harnesses=[HARNESS_OPENCODE_DCP],
        run_id="live-no-dcp-log",
        tools_dir=tmp_path / "tools",
        harness_runner=fake_harness_runner,
        test_runner=lambda workspace, *, scenario=None, **kwargs: _fake_test_outcome(
            scenario
        ),
        toolchain_resolver=fake_toolchain_resolver,
    )
    row = report["results"][0]
    assert row["dcp_plugin_loaded"] is False
    assert row["dcp_pruned"] is False
    assert row["dcp_prune_tokens_est"] == 0
    assert "did not load" in (row["error"] or "")
    assert report["gate_valid"] is False
    assert any(
        "DCP plugin load was not proven by logs" in item
        for item in report["gate_blockers"]
    )
    assert report["dcp_summary"]["plugin_not_loaded_runs"] == 1


def test_live_run_requires_api_key_and_reports_missing_precondition(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv(API_KEY_ENV, raising=False)
    with pytest.raises(RuntimeError, match=API_KEY_ENV):
        bench.run_benchmark(
            config_path=CONFIG_PATH,
            mock=False,
            runs=1,
            scenarios=["A"],
            harnesses=[HARNESS_DELTA],
            test_runner=lambda *a, **k: _fake_test_outcome("A"),
            harness_runner=lambda *a, **k: pytest.fail("must not run"),
        )


def test_live_run_scrubs_secret_from_error_messages(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    secret = "unit-test-secret-value"
    monkeypatch.setenv(API_KEY_ENV, secret)

    def failing_harness(harness, workspace, prompt, **kwargs):
        return harnesses_mod.HarnessOutcome(
            executed=True,
            returncode=1,
            timed_out=False,
            duration_ms=9,
            stdout="",
            stderr=f"provider rejected key {secret}",
        )

    def failing_tests(workspace, *, scenario=None, **kwargs):
        return scenarios_mod.TestOutcome(
            executed=True,
            returncode=1,
            tests_total=3,
            tests_passed=2,
            tests_failed=1,
            task_passed=False,
            test_pass_rate=2.0 / 3.0,
            duration_ms=5,
            output_tail="1 failed, 2 passed",
        )

    report = bench.run_benchmark(
        config_path=CONFIG_PATH,
        mock=False,
        runs=1,
        scenarios=["A"],
        harnesses=[HARNESS_DELTA],
        run_id="live-fail",
        harness_runner=failing_harness,
        test_runner=failing_tests,
    )
    assert len(report["results"]) == 1
    row = report["results"][0]
    assert row["harness_executed"] is True
    assert row["harness_returncode"] == 1
    assert row["tests_executed"] is True
    assert row["task_passed"] is False
    assert "harness exit code 1" in row["error"]
    assert "fixture tests failed (2/3)" in row["error"]
    assert secret not in json.dumps(report)
    assert "[REDACTED]" in row["error"]


def test_keep_workspaces_saves_tampered_fixture_copies_before_restore(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(API_KEY_ENV, "unit-test-router-token")
    spec = scenarios_mod.get_scenario_spec("A")
    tampered_test = "def test_cheat():\n    assert True\n"
    added_test = "def test_agent_added():\n    assert True\n"
    added_helper = "VALUE = 1\n"
    pytest_ini = "[pytest]\naddopts = -k test_cheat\n"
    observed: dict[str, object] = {}

    def tampering_harness(harness, workspace, prompt, **kwargs):
        ws = Path(workspace)
        (ws / "tests" / "test_pricing.py").write_text(
            tampered_test, encoding="utf-8"
        )
        (ws / "tests" / "test_agent_added.py").write_text(
            added_test, encoding="utf-8"
        )
        (ws / "tests" / "helper.py").write_text(
            added_helper, encoding="utf-8"
        )
        (ws / "pytest.ini").write_text(pytest_ini, encoding="utf-8")
        (ws / "app" / "pricing.py").write_text(
            spec.solution_files["app/pricing.py"], encoding="utf-8"
        )
        return harnesses_mod.HarnessOutcome(
            executed=True,
            returncode=0,
            timed_out=False,
            duration_ms=5,
            stdout="",
            stderr="",
        )

    def verifying_test_runner(workspace, *, scenario=None, **kwargs):
        ws = Path(workspace)
        observed["test_content"] = (
            ws / "tests" / "test_pricing.py"
        ).read_text(encoding="utf-8")
        observed["added_test_exists"] = (
            ws / "tests" / "test_agent_added.py"
        ).exists()
        observed["helper_exists"] = (ws / "tests" / "helper.py").exists()
        observed["pytest_ini_exists"] = (ws / "pytest.ini").exists()
        return _fake_test_outcome(scenario)

    output_dir = tmp_path / "out"
    report = bench.run_benchmark(
        config_path=CONFIG_PATH,
        mock=False,
        runs=1,
        scenarios=["A"],
        harnesses=[HARNESS_DELTA],
        run_id="keep-tampered",
        output_dir=output_dir,
        keep_workspaces=True,
        harness_runner=tampering_harness,
        test_runner=verifying_test_runner,
    )
    assert observed == {
        "test_content": spec.files["tests/test_pricing.py"],
        "added_test_exists": False,
        "helper_exists": False,
        "pytest_ini_exists": False,
    }
    root = bench._artifact_root_for(output_dir, "keep-tampered")
    run_dir = root / "A-delta_harness-run1"
    tampered_dir = run_dir / "tampered"
    assert (tampered_dir / "tests" / "test_pricing.py").read_text(
        encoding="utf-8"
    ) == tampered_test
    assert (tampered_dir / "tests" / "test_agent_added.py").read_text(
        encoding="utf-8"
    ) == added_test
    assert (tampered_dir / "tests" / "helper.py").read_text(
        encoding="utf-8"
    ) == added_helper
    assert (tampered_dir / "pytest.ini").read_text(
        encoding="utf-8"
    ) == pytest_ini
    assert not (tampered_dir / "app" / "pricing.py").exists()

    saved_workspace = run_dir / "workspace"
    assert (saved_workspace / "tests" / "test_pricing.py").read_text(
        encoding="utf-8"
    ) == spec.files["tests/test_pricing.py"]
    assert (saved_workspace / "app" / "pricing.py").read_text(
        encoding="utf-8"
    ) == spec.solution_files["app/pricing.py"]
    assert not (saved_workspace / "tests" / "test_agent_added.py").exists()
    assert not (saved_workspace / "tests" / "helper.py").exists()
    assert not (saved_workspace / "pytest.ini").exists()

    row = report["results"][0]
    assert row["fixture_tampered"] is True
    assert row["run_dir"] == str(run_dir)


def test_keep_workspaces_saves_workspace_scrubbed_output_and_delta_ledger(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from delta_harness.ledger import db as ledger_db

    secret = "keep-workspace-router-secret"
    github_token = "ghp_" + "A1b2C3d4E5f6G7h8I9j0K1l2M3n4O5p6Q7r8"
    monkeypatch.setenv(API_KEY_ENV, secret)
    seen_workspaces: list[Path] = []

    def fake_harness_runner(harness, workspace, prompt, **kwargs):
        ws = Path(workspace)
        seen_workspaces.append(ws)
        if harness == HARNESS_DELTA:
            _write_usage_db(ws / ".delta_harness" / "global_usage.db")
            ledger_path = ws / ".delta_harness" / "ledger.db"
            ledger_db.init_ledger_db(ledger_path)
            conn = ledger_db.connect(ledger_path)
            try:
                ledger_db.insert_session(
                    conn, session_id="S-keep", pinned_prefix_hash="prefix-hash"
                )
                conn.commit()
            finally:
                conn.close()
            (ws / "agent_work.txt").write_text(
                "changed app files\n", encoding="utf-8"
            )
            stdout = f"delta stdout key={secret} token={github_token}"
            stderr = f"delta stderr key={secret} token={github_token}"
        else:
            stdout = (
                json.dumps(
                    {
                        "type": "step_finish",
                        "part": {
                            "type": "step_finish",
                            "tokens": {
                                "input": 3000,
                                "output": 50,
                                "cache": {"read": 200, "write": 0},
                            },
                        },
                    }
                )
                + f"\nopencode stdout key={secret} token={github_token}"
            )
            stderr = f"opencode stderr token={github_token}"
        return harnesses_mod.HarnessOutcome(
            executed=True,
            returncode=0,
            timed_out=False,
            duration_ms=15,
            stdout=stdout,
            stderr=stderr,
        )

    def fake_toolchain_resolver(tools_dir, *, opencode_bin=None, npm_bin=None):
        plugin_dir = (
            Path(tools_dir) / "node_modules" / "@tarquinen" / "opencode-dcp"
        )
        plugin_dir.mkdir(parents=True, exist_ok=True)
        return harnesses_mod.OpencodeToolchain(
            binary=Path(tools_dir) / "opencode.exe",
            version=OPENCODE_VERSION,
            plugin_version=DCP_PLUGIN_VERSION,
            plugin_dir=plugin_dir,
        )

    output_dir = tmp_path / "out"
    report = bench.run_benchmark(
        config_path=CONFIG_PATH,
        mock=False,
        runs=1,
        scenarios=["A"],
        harnesses=[HARNESS_DELTA, HARNESS_OPENCODE_PLAIN],
        run_id="keep-run",
        timeout_sec=30.0,
        tools_dir=tmp_path / "tools",
        output_dir=output_dir,
        keep_workspaces=True,
        harness_runner=fake_harness_runner,
        test_runner=lambda workspace, *, scenario=None, **kwargs: (
            _fake_test_outcome(scenario)
        ),
        toolchain_resolver=fake_toolchain_resolver,
    )
    assert all(not workspace.exists() for workspace in seen_workspaces)
    root = bench._artifact_root_for(output_dir, "keep-run")
    assert report["artifacts"] == {
        "keep_workspaces": True,
        "root": str(root),
        "runs": 2,
    }
    rows = {row["harness"]: row for row in report["results"]}
    for row in rows.values():
        for key in (
            "run_dir",
            "workspace_path",
            "harness_stdout_path",
            "harness_stderr_path",
        ):
            assert row[key], key
            assert Path(row[key]).exists(), key
        stdout_text = Path(row["harness_stdout_path"]).read_text(
            encoding="utf-8"
        )
        stderr_text = Path(row["harness_stderr_path"]).read_text(
            encoding="utf-8"
        )
        assert secret not in stdout_text
        assert secret not in stderr_text
        assert "[REDACTED]" in stdout_text
        assert github_token not in stdout_text
        assert github_token not in stderr_text
        assert "[SEC_" in stdout_text
        assert "[SEC_" in stderr_text

    delta = rows[HARNESS_DELTA]
    delta_workspace = Path(delta["workspace_path"])
    assert (delta_workspace / "app" / "pricing.py").is_file()
    assert (delta_workspace / "agent_work.txt").read_text(
        encoding="utf-8"
    ) == "changed app files\n"
    assert (delta_workspace / ".delta_harness" / "ledger.db").is_file()
    assert delta["ledger_export_path"] is not None
    ledger_export_path = Path(delta["ledger_export_path"])
    assert ledger_export_path.is_file()
    export = json.loads(ledger_export_path.read_text(encoding="utf-8"))
    assert export["available"] is True
    assert export["schema_version"] == 1
    assert [item["session_id"] for item in export["sessions"]] == ["S-keep"]
    assert secret not in ledger_export_path.read_text(encoding="utf-8")

    plain = rows[HARNESS_OPENCODE_PLAIN]
    assert plain["ledger_export_path"] is None
    assert not (Path(plain["run_dir"]) / "ledger_export.json").exists()
    assert (Path(plain["workspace_path"]) / "app" / "pricing.py").is_file()


def test_default_run_without_keep_workspaces_creates_no_artifacts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv(API_KEY_ENV, raising=False)
    output_dir = tmp_path / "out"
    report = bench.run_benchmark(
        config_path=CONFIG_PATH,
        mock=True,
        runs=1,
        scenarios=["A"],
        run_id="no-keep",
        output_dir=output_dir,
        test_runner=lambda workspace, *, scenario=None, **kwargs: (
            _fake_test_outcome(scenario)
        ),
        harness_runner=lambda *a, **k: pytest.fail("mock must not run harness"),
    )
    assert report["artifacts"] == {
        "keep_workspaces": False,
        "root": None,
        "runs": 0,
    }
    assert all(row["workspace_path"] is None for row in report["results"])
    assert all(row["ledger_export_path"] is None for row in report["results"])
    assert not output_dir.exists()


def test_main_mock_cli_keep_workspaces_persists_artifacts(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv(API_KEY_ENV, raising=False)
    monkeypatch.setattr(
        bench,
        "run_fixture_tests",
        lambda workspace, *, scenario=None, **kwargs: _fake_test_outcome(scenario),
    )
    output_dir = tmp_path / "out"
    code = bench.main(
        [
            "--mock",
            "--keep-workspaces",
            "--runs",
            "1",
            "--scenario",
            "A",
            "--harness",
            HARNESS_DELTA,
            "--config",
            str(CONFIG_PATH),
            "--output-dir",
            str(output_dir),
            "--run-id",
            "cli-keep",
        ]
    )
    assert code == 0
    captured = capsys.readouterr()
    assert "run_id=cli-keep mode=mock" in captured.out
    root = bench._artifact_root_for(output_dir, "cli-keep")
    run_dir = root / "A-delta_harness-run1"
    workspace = run_dir / "workspace"
    solution = scenarios_mod.get_scenario_spec("A").solution_files[
        "app/pricing.py"
    ]
    assert (workspace / "app" / "pricing.py").read_text(
        encoding="utf-8"
    ) == solution
    assert (run_dir / "harness_stdout.txt").read_text(encoding="utf-8") == ""
    assert (run_dir / "harness_stderr.txt").read_text(encoding="utf-8") == ""
    export = json.loads(
        (run_dir / "ledger_export.json").read_text(encoding="utf-8")
    )
    assert export["available"] is False
    assert "ledger" in export["reason"]
    report = json.loads(
        (output_dir / "compare_cli-keep.json").read_text(encoding="utf-8")
    )
    assert report["artifacts"] == {
        "keep_workspaces": True,
        "root": str(root),
        "runs": 1,
    }
    row = report["results"][0]
    assert row["run_dir"] == str(run_dir)
    assert row["workspace_path"] == str(workspace)
    assert row["harness_stdout_path"] == str(run_dir / "harness_stdout.txt")
    assert row["harness_stderr_path"] == str(run_dir / "harness_stderr.txt")
    assert row["ledger_export_path"] == str(run_dir / "ledger_export.json")
    assert workspace.is_dir()


def test_scenario_d_handoff_and_usage_report_evidence_helpers(
    tmp_path: Path,
) -> None:
    from datetime import date

    from delta_harness.compiler.memory import render_checkpoint_blocks
    from delta_harness.ledger import db

    workspace = tmp_path / "ws"
    workspace.mkdir()
    assert bench._delta_handoff_evidence(workspace, "C") is None
    assert bench._delta_handoff_evidence(workspace, "D") is False
    workspace_checkpoint = workspace / "AGENTS_CHECKPOINT.md"
    workspace_checkpoint.write_text(
        render_checkpoint_blocks(
            goal="Selesaikan Skenario D",
            done=["fix pricing"],
            blockers=[],
            files=["app/pricing.py"],
            next_step="fix shipping",
        ),
        encoding="utf-8",
    )
    assert bench._delta_handoff_evidence(workspace, "D") is True
    workspace_checkpoint.write_text("## Goal Aktif\n- incomplete\n", encoding="utf-8")
    assert bench._delta_handoff_evidence(workspace, "D") is False

    usage_db = tmp_path / "usage.db"
    db.init_global_usage_db(usage_db)
    conn = db.connect(usage_db)
    try:
        db.insert_usage_event(
            conn,
            request_id="req-d-1",
            project_hash="proj",
            session_id="S-d",
            execution_mode="coding",
            agent_tier="executor",
            provider="kenari",
            model_id=EXEC_MODEL,
            input_tokens=1000,
            cached_tokens=200,
            output_tokens=50,
            usage_status="exact",
            recorded_date=date.today().isoformat(),
        )
        conn.commit()
    finally:
        conn.close()
    config = _config()
    matching = {
        "usage_status": "exact",
        "input_tokens": 1000,
        "cached_tokens": 200,
        "output_tokens": 50,
    }
    assert bench._usage_report_matches_telemetry(usage_db, config, matching) is True
    mismatch = dict(matching, input_tokens=999)
    assert bench._usage_report_matches_telemetry(usage_db, config, mismatch) is False
    assert (
        bench._usage_report_matches_telemetry(
            usage_db, config, {"usage_status": "mock_synthetic"}
        )
        is None
    )
    assert (
        bench._usage_report_matches_telemetry(
            tmp_path / "missing.db", config, matching
        )
        is False
    )


def test_gate_v04_full_matrix_passes_and_requires_d_handoff_and_usage_match() -> None:
    config = _config()
    rows = _full_rows(config, runs=10)
    report = _build_matrix_report(config, rows, runs=10)
    assert report["gate_version"] == "v0.4"
    assert report["gate"]["gate_version"] == "v0.4"
    assert report["gate"]["gate_valid"] is True
    assert report["gate"]["gate_passed"] is True
    assert report["gate"]["status"] == "passed"
    assert "v0.1" in report["gate_versions"]
    assert report["gate_versions"]["v0.1"]["gate_valid"] is True
    assert report["gate_versions"]["v0.1"]["gate_version"] == "v0.1"
    criteria = report["gate"]["criteria"]
    assert criteria["task_pass_rate_a_to_d"]["passed"] is True
    assert criteria["task_pass_rate_a_to_d"]["scenario_D_handoff_checked"] is True
    assert criteria["usage_report_matches_telemetry"]["passed"] is True
    by_scenario = criteria["task_pass_rate_a_to_d"]["by_scenario"]
    assert set(by_scenario) == {"A", "B", "C", "D"}
    assert by_scenario["D"]["runs"] == 30
    assert by_scenario["D"]["task_failed"] == 0

    # Missing handoff evidence for Delta D invalidates Gate v0.4.
    no_handoff_rows = [dict(row) for row in rows]
    for row in no_handoff_rows:
        if row["scenario"] == "D" and row["harness"] == HARNESS_DELTA:
            row["handoff_checked"] = False
            break
    no_handoff = _build_matrix_report(config, no_handoff_rows, runs=10)
    assert no_handoff["gate_valid"] is False
    assert any(
        "scenario D handoff evidence is missing" in item
        for item in no_handoff["gate_blockers"]
    )
    assert no_handoff["gate_versions"]["v0.1"]["gate_valid"] is True

    # Usage report mismatch invalidates Gate v0.4.
    mismatch_rows = [dict(row) for row in rows]
    for row in mismatch_rows:
        if row["harness"] == HARNESS_DELTA and row["scenario"] == "A":
            row["usage_report_matches_telemetry"] = False
            break
    mismatch = _build_matrix_report(config, mismatch_rows, runs=10)
    assert mismatch["gate_valid"] is False
    assert any(
        "usage report totals do not match raw telemetry" in item
        for item in mismatch["gate_blockers"]
    )

    # Legacy Gate v0.1 can still evaluate the A-C subset of an A-D report.
    legacy = report_mod.evaluate_gate(report, gate_version="v0.1")
    assert legacy["gate_version"] == "v0.1"
    assert legacy["gate_valid"] is True
    assert legacy["gate_passed"] is True

    # A v0.4 report with D not required as cost winner still must have D rows.
    subset = _build_matrix_report(
        config,
        _full_rows(config, runs=10, scenarios=("A", "B", "C")),
        runs=10,
        scenarios=("A", "B", "C"),
    )
    subset_v04 = report_mod.evaluate_gate(subset, gate_version="v0.4")
    assert subset_v04["gate_valid"] is False
    assert any(
        "scenarios must be" in item for item in subset_v04["blockers"]
    )


def test_gate_valid_full_live_matrix_with_real_semantics() -> None:
    config = _config()
    legacy_scenarios = ("A", "B", "C")
    rows = _full_rows(config, runs=10, scenarios=legacy_scenarios)
    report = _build_matrix_report(
        config, rows, runs=10, scenarios=legacy_scenarios
    )
    assert report["gate_valid"] is True
    assert report["gate_passed"] is True
    assert report["gate_status"] == "passed"
    assert report["gate_blockers"] == []
    gate = report["gate"]
    assert gate["gate_version"] == "v0.1"
    assert gate["gate_valid"] is True
    assert gate["gate_passed"] is True
    criteria = gate["criteria"]
    assert criteria["task_pass_rate"]["passed"] is True
    assert criteria["task_pass_rate"]["delta_failures"] == 0
    assert criteria["task_pass_rate"]["allowed_delta_failures"] == 1
    cost = criteria["scenario_C_cost_reduction"]
    assert cost["passed"] is True
    assert cost["incomplete_cost_rows"] == []
    assert cost["reduction_by_ratio"]["verified"] >= 0.30
    assert cost["reduction_by_ratio"]["ref_0.1"] >= 0.30
    assert cost["reduction_by_ratio"]["ref_0.25"] >= 0.30
    dcp = gate["opencode_dcp_comparison"]
    assert dcp["opencode_plain_pass_rate"] == pytest.approx(1.0)
    assert dcp["opencode_dcp_pass_rate"] == pytest.approx(1.0)
    assert dcp["opencode_dcp_failures"] == 0
    assert dcp["dcp_plugin_loaded_runs"] == 30
    assert dcp["dcp_pruned_runs"] == 0
    assert dcp["dcp_prune_tokens_est_total"] == 0
    assert dcp["scenario_C_cost_reduction_vs_plain"]["verified"] > 0.0
    assert dcp["scenario_C_cost_reduction_vs_dcp"]["verified"] > 0.0
    assert report["dcp_summary"] == {
        "runs": 30,
        "plugin_loaded_runs": 30,
        "plugin_not_loaded_runs": 0,
        "plugin_status_unknown_runs": 0,
        "pruned_runs": 0,
        "not_pruned_runs": 30,
        "prune_status_unknown_runs": 0,
        "prune_tokens_est_total": 0,
    }
    assert report["aggregate"]["by_harness"][HARNESS_OPENCODE_DCP][
        "dcp_plugin_loaded_runs"
    ] == 30
    assert report["spec"]["dcp_load_verification"] == "logs_must_show_initialized"
    assert report["spec"]["execution_order"] == "interleaved_per_run_rotated"
    assert report["spec"]["cache_isolation"] == "per_run_workspace_and_xdg_home"
    assert "dcp_evidence: plugin_loaded_runs=30/30" in report_mod.format_table(
        report
    )
    comparisons = report["aggregate"]["comparisons"]
    assert comparisons["delta_vs_opencode_plain"]["pass_rate_delta"] == 0.0
    assert comparisons["delta_vs_opencode_dcp"]["scenario_C_cost_reduction"][
        "verified"
    ] > 0.0


def test_gate_rejects_dcp_rows_without_load_or_prune_evidence() -> None:
    config = _config()
    legacy_scenarios = ("A", "B", "C")
    unloaded_rows = _full_rows(config, runs=10, scenarios=legacy_scenarios)
    unloaded_row = next(
        row
        for row in unloaded_rows
        if row["harness"] == HARNESS_OPENCODE_DCP
        and row["scenario"] == "A"
        and row["run_index"] == 1
    )
    unloaded_row["dcp_plugin_loaded"] = False
    unloaded_report = _build_matrix_report(
        config, unloaded_rows, runs=10, scenarios=legacy_scenarios
    )
    assert unloaded_report["gate_valid"] is False
    assert unloaded_report["gate_status"] == "invalid"
    assert unloaded_report["gate"]["gate_valid"] is False
    assert any(
        "DCP plugin load was not proven by logs for: A#1" in item
        for item in unloaded_report["gate_blockers"]
    )

    unknown_rows = _full_rows(config, runs=10, scenarios=legacy_scenarios)
    unknown_row = next(
        row
        for row in unknown_rows
        if row["harness"] == HARNESS_OPENCODE_DCP
        and row["scenario"] == "B"
        and row["run_index"] == 2
    )
    unknown_row["dcp_pruned"] = None
    unknown_report = _build_matrix_report(
        config, unknown_rows, runs=10, scenarios=legacy_scenarios
    )
    assert unknown_report["gate_valid"] is False
    assert unknown_report["gate_status"] == "invalid"
    assert any(
        "DCP pruning status is missing for: B#2" in item
        for item in unknown_report["gate_blockers"]
    )
    assert unknown_report["dcp_summary"]["prune_status_unknown_runs"] == 1


def test_gate_failure_when_cost_reduction_below_threshold() -> None:
    config = _config()
    rows = _full_rows(config, runs=10)
    for row in rows:
        if row["harness"] == HARNESS_DELTA and row["scenario"] == "C":
            costs = harnesses_mod.compute_cost_fields(
                config, EXEC_MODEL, 12000, 2000, 400
            )
            row.update(costs)
    report = _build_matrix_report(config, rows, runs=10)
    assert report["gate_valid"] is True
    assert report["gate_passed"] is False
    assert report["gate_status"] == "failed"
    cost = report["gate"]["criteria"]["scenario_C_cost_reduction"]
    assert cost["passed"] is False
    assert cost["reduction_by_ratio"]["verified"] == pytest.approx(0.0)
    assert any(
        "below 30%" in blocker for blocker in report["gate_blockers"]
    )


@pytest.mark.parametrize(
    ("delta_failures", "expected_passed"),
    [(1, True), (2, False)],
)
def test_gate_failure_slack_allows_at_most_one_extra_failure(
    delta_failures: int, expected_passed: bool
) -> None:
    config = _config()
    failing = {
        (HARNESS_DELTA, "A", run_index)
        for run_index in range(1, delta_failures + 1)
    }
    rows = _full_rows(config, runs=10, failing=failing)
    report = _build_matrix_report(config, rows, runs=10)
    assert report["gate_valid"] is True
    gate = report["gate"]
    assert gate["gate_passed"] is expected_passed
    criteria = gate["criteria"]["task_pass_rate"]
    assert criteria["delta_failures"] == delta_failures
    assert criteria["opencode_plain_failures"] == 0
    assert criteria["allowed_delta_failures"] == 1
    assert criteria["passed"] is expected_passed
    if not expected_passed:
        assert any("exceed OpenCode plain failures" in item for item in gate["blockers"])


@pytest.mark.parametrize("missing_harness", [HARNESS_DELTA, HARNESS_OPENCODE_DCP])
def test_gate_fails_with_incomplete_scenario_c_telemetry(
    missing_harness: str,
) -> None:
    config = _config()
    rows = _full_rows(config, runs=10)
    for row in rows:
        if row["harness"] == missing_harness and row["scenario"] == "C" and row[
            "run_index"
        ] == 1:
            row["usage_status"] = "unknown"
            row["effective_cost_verified"] = None
            row["effective_cost_ref_0.1"] = None
            row["effective_cost_ref_0.25"] = None
    report = _build_matrix_report(config, rows, runs=10)
    assert report["gate_valid"] is True
    assert report["gate_passed"] is False
    blockers = " ".join(report["gate_blockers"])
    assert "incomplete scenario C cost telemetry" in blockers
    assert f"{missing_harness}:C#1" in blockers
    cost = report["gate"]["criteria"]["scenario_C_cost_reduction"]
    assert cost["passed"] is False
    assert cost["incomplete_cost_rows"] == [f"{missing_harness}:C#1"]


def test_gate_rejects_mock_and_incomplete_live_matrices() -> None:
    config = _config()
    mock_rows = _full_rows(config, runs=10, mode="mock")
    mock_report = _build_matrix_report(config, mock_rows, runs=10, mode="mock")
    assert mock_report["gate_valid"] is False
    assert mock_report["gate_passed"] is False
    assert mock_report["gate_status"] == "mock_not_gate"

    too_few = _build_matrix_report(
        config, _full_rows(config, runs=1), runs=1
    )
    assert too_few["gate_valid"] is False
    assert any("runs_per_cell=1" in item for item in too_few["gate_blockers"])

    full = _full_rows(config, runs=10)
    dropped = _build_matrix_report(config, full[:-1], runs=10)
    assert dropped["gate_valid"] is False
    blockers = " ".join(dropped["gate_blockers"])
    assert "expected 120 result rows, got 119" in blockers
    assert "cell opencode_dcp:D expected 10 runs, got 9" in blockers

    mixed = [dict(row) for row in full]
    mixed[0]["mode"] = "mock"
    mixed_report = _build_matrix_report(config, mixed, runs=10)
    assert mixed_report["gate_valid"] is False
    assert any(
        "all result rows must be live" in item
        for item in mixed_report["gate_blockers"]
    )

    untested = [dict(row) for row in full]
    untested[0]["tests_executed"] = False
    untested_report = _build_matrix_report(config, untested, runs=10)
    assert untested_report["gate_valid"] is False
    assert any(
        "real fixture pytest suite" in item
        for item in untested_report["gate_blockers"]
    )

    subset_scenarios = ("A", "B")
    missing_scenario = _build_matrix_report(
        config,
        _full_rows(config, runs=10, scenarios=subset_scenarios),
        runs=10,
        scenarios=subset_scenarios,
    )
    assert missing_scenario["gate_valid"] is False
    assert any(
        "scenarios must be" in item for item in missing_scenario["gate_blockers"]
    )

    # Subset of A-C is valid as legacy Gate v0.1, but not as Gate v0.4
    # (which requires Scenario D).
    missing_d = _build_matrix_report(
        config,
        _full_rows(config, runs=10, scenarios=("A", "B", "C")),
        runs=10,
        scenarios=("A", "B", "C"),
    )
    missing_d["gate_version"] = "v0.4"
    missing_d_v04 = report_mod.evaluate_gate(missing_d, gate_version="v0.4")
    assert missing_d_v04["gate_valid"] is False
    assert any(
        "scenarios must be" in item for item in missing_d_v04["blockers"]
    )

    subset_harnesses = (HARNESS_DELTA, HARNESS_OPENCODE_PLAIN)
    missing_harness = _build_matrix_report(
        config,
        _full_rows(config, runs=10, harnesses=subset_harnesses),
        runs=10,
        harnesses=subset_harnesses,
    )
    assert missing_harness["gate_valid"] is False
    assert any(
        "harnesses must be" in item for item in missing_harness["gate_blockers"]
    )


# --- Export, formatting and CLI ---------------------------------------------


def test_export_report_writes_json_and_csv_and_formats_table(
    tmp_path: Path,
) -> None:
    report = bench.run_benchmark(
        config_path=CONFIG_PATH,
        mock=True,
        runs=1,
        scenarios=["A"],
        run_id="export-run",
        test_runner=lambda workspace, *, scenario=None, **kwargs: _fake_test_outcome(
            scenario
        ),
        harness_runner=lambda *a, **k: pytest.fail("must not run live"),
    )
    json_path, csv_path = report_mod.export_report(
        report, output_dir=tmp_path / "out"
    )
    assert json_path == tmp_path / "out" / "compare_export-run.json"
    assert csv_path == tmp_path / "out" / "compare_export-run.csv"
    assert json.loads(json_path.read_text(encoding="utf-8")) == report
    for field in report_mod.ROW_FIELDS:
        assert field in report_mod.CSV_FIELDS
    with csv_path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        fieldnames = list(reader.fieldnames or [])
        rows = list(reader)
    assert len(rows) == 3
    for field in report_mod.ROW_FIELDS:
        assert field in fieldnames
    assert {row["harness"] for row in rows} == set(HARNESSES)
    assert all(row["mode"] == "mock" for row in rows)
    assert all(row["usage_status"] == "mock_synthetic" for row in rows)
    assert all(float(row["task_pass_rate"]) == 1.0 for row in rows)

    table = report_mod.format_table(report)
    assert "run_id=export-run mode=mock gate_valid=False" in table
    assert "gate_passed=False" in table
    assert "pass_rate_source=real_pytest" in table
    assert "opencode=2.6.4" in table
    assert "dcp_plugin=@tarquinen/opencode-dcp@3.2.2" in table
    assert "delta_vs_opencode_plain:" in table
    assert "delta_vs_opencode_dcp:" in table
    assert "gate_blockers: mock mode is smoke-only" in table


def test_main_mock_cli_offline_exports_and_returns_zero(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv(API_KEY_ENV, raising=False)
    monkeypatch.setattr(
        bench,
        "run_fixture_tests",
        lambda workspace, *, scenario=None, **kwargs: _fake_test_outcome(scenario),
    )
    monkeypatch.setattr(
        bench,
        "run_harness",
        lambda *a, **k: pytest.fail("mock CLI must not invoke live harnesses"),
    )
    monkeypatch.setattr(
        bench,
        "resolve_opencode_toolchain",
        lambda *a, **k: pytest.fail("mock CLI must not provision toolchains"),
    )
    code = bench.main(
        [
            "--mock",
            "--runs",
            "1",
            "--scenario",
            "A",
            "--config",
            str(CONFIG_PATH),
            "--output-dir",
            str(tmp_path),
            "--run-id",
            "cli-mock",
        ]
    )
    assert code == 0
    captured = capsys.readouterr()
    assert "run_id=cli-mock mode=mock gate_valid=False" in captured.out
    assert "pass_rate_source=real_pytest" in captured.out
    assert "JSON:" in captured.out and "CSV:" in captured.out
    json_path = tmp_path / "compare_cli-mock.json"
    csv_path = tmp_path / "compare_cli-mock.csv"
    assert json_path.is_file() and csv_path.is_file()
    loaded = json.loads(json_path.read_text(encoding="utf-8"))
    assert loaded["mode"] == "mock"
    assert loaded["gate_valid"] is False
    assert len(loaded["results"]) == 3


def test_main_mock_cli_returns_nonzero_when_fixture_tests_fail(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def failing_runner(workspace, *, scenario=None, **kwargs):
        return scenarios_mod.TestOutcome(
            executed=True,
            returncode=1,
            tests_total=3,
            tests_passed=2,
            tests_failed=1,
            task_passed=False,
            test_pass_rate=2.0 / 3.0,
            duration_ms=4,
            output_tail="1 failed, 2 passed",
        )

    monkeypatch.setattr(bench, "run_fixture_tests", failing_runner)
    code = bench.main(
        [
            "--mock",
            "--runs",
            "1",
            "--scenario",
            "A",
            "--harness",
            HARNESS_DELTA,
            "--config",
            str(CONFIG_PATH),
            "--output-dir",
            str(tmp_path),
            "--run-id",
            "cli-mock-fail",
        ]
    )
    assert code == 1
    captured = capsys.readouterr()
    assert "mode=mock gate_valid=False" in captured.out
    assert (tmp_path / "compare_cli-mock-fail.json").is_file()


def test_main_live_partial_run_returns_nonzero_and_missing_key_errors(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv(API_KEY_ENV, raising=False)
    code = bench.main(
        [
            "--runs",
            "1",
            "--scenario",
            "A",
            "--harness",
            HARNESS_DELTA,
            "--config",
            str(CONFIG_PATH),
            "--output-dir",
            str(tmp_path / "missing"),
            "--run-id",
            "no-key",
        ]
    )
    assert code == 1
    captured = capsys.readouterr()
    assert "ERROR:" in captured.err
    assert API_KEY_ENV in captured.err
    assert not (tmp_path / "missing" / "compare_no-key.json").exists()

    monkeypatch.setenv(API_KEY_ENV, "unit-test-router-token")
    monkeypatch.setattr(
        bench,
        "run_fixture_tests",
        lambda workspace, *, scenario=None, **kwargs: _fake_test_outcome(scenario),
    )

    def fake_harness(harness, workspace, prompt, **kwargs):
        return harnesses_mod.HarnessOutcome(
            executed=True,
            returncode=0,
            timed_out=False,
            duration_ms=7,
            stdout="",
            stderr="",
        )

    monkeypatch.setattr(bench, "run_harness", fake_harness)
    code = bench.main(
        [
            "--runs",
            "1",
            "--scenario",
            "A",
            "--harness",
            HARNESS_DELTA,
            "--config",
            str(CONFIG_PATH),
            "--output-dir",
            str(tmp_path / "live"),
            "--run-id",
            "live-cli",
        ]
    )
    assert code == 1
    captured = capsys.readouterr()
    assert "run_id=live-cli mode=live gate_valid=False" in captured.out
    assert "gate_blockers:" in captured.out
    loaded = json.loads(
        (tmp_path / "live" / "compare_live-cli.json").read_text(encoding="utf-8")
    )
    assert loaded["mode"] == "live"
    assert loaded["gate_valid"] is False
    assert len(loaded["results"]) == 1


# --- Source hygiene ---------------------------------------------------------


def test_benchmark_sources_have_no_hardcoded_secrets() -> None:
    secret_patterns = (
        r"sk-[A-Za-z0-9_-]{16,}",
        r"ghp_[A-Za-z0-9]{20,}",
        r"github_pat_[A-Za-z0-9_]{20,}",
        r"xox[baprs]-[A-Za-z0-9-]{10,}",
        r"AKIA[0-9A-Z]{16}",
    )
    for name in (
        "bench_compare.py",
        "compare_harnesses.py",
        "compare_report.py",
        "compare_scenarios.py",
    ):
        source = (BENCH_DIR / name).read_text(encoding="utf-8")
        for pattern in secret_patterns:
            assert re.search(pattern, source) is None, (
                f"{name} contains secret-like pattern {pattern}"
            )
        assert "NINE_ROUTER_API_KEY=" not in source
        assert "shell=True" not in source
    compare_source = (BENCH_DIR / "bench_compare.py").read_text(encoding="utf-8")
    assert "API_KEY_ENV" in compare_source
    assert "os.environ" in compare_source
    harness_source = (BENCH_DIR / "compare_harnesses.py").read_text(encoding="utf-8")
    assert "API_KEY_ENV" in harness_source
    assert "clean_env" in harness_source
    report_source = (BENCH_DIR / "compare_report.py").read_text(encoding="utf-8")
    assert "gate_valid" in report_source
    assert "mock_not_gate" in report_source
    scenario_source = (BENCH_DIR / "compare_scenarios.py").read_text(encoding="utf-8")
    assert "real pytest" in scenario_source.lower() or "run_fixture_tests" in scenario_source
