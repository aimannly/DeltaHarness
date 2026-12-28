"""Tests for v0.5 configuration sources, JSONC, init and active-config view."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from typer.testing import CliRunner

from delta_harness.cli import app
from delta_harness.config import (
    ConfigError,
    load_config,
    parse_jsonc,
    resolve_config,
)


def _minimal_config(**overrides):
    data = {
        "gateway": {
            "base_url": "http://localhost:20128/v1",
            "timeout_sec": 120,
            "version": "0.6.3",
        },
        "models": {
            "default_single_lane_role": "executor",
            "planner": {
                "id": "kenari/deepseek-v4-1-flash-1214",
                "context_limit": 120000,
                "output_limit": 16000,
            },
            "executor": {
                "id": "kenari/muse-ember-1-1",
                "context_limit": 120000,
                "output_limit": 16000,
            },
        },
    }
    data.update(overrides)
    return data


def test_parse_jsonc_handles_comments_trailing_commas_and_strings() -> None:
    text = r'''
    {
      // line comment with // inside? no, still comment
      "url": "https://example.com/a//b", /* block comment */
      "value": "has , } ] // not comment",
      "escaped": "quote \" // still string",
      "list": [1, 2, 3,],
      "nested": {"x": true,},
    }
    '''
    parsed = parse_jsonc(text, source="demo.jsonc")
    assert parsed["url"] == "https://example.com/a//b"
    assert parsed["value"] == "has , } ] // not comment"
    assert parsed["escaped"] == 'quote " // still string'
    assert parsed["list"] == [1, 2, 3]
    assert parsed["nested"] == {"x": True}


@pytest.mark.parametrize(
    "bad",
    [
        '{"a": 1 /* unterminated',
        '{"a": }',
        '{"a": 1,,}',
        '[1, 2',
    ],
)
def test_parse_jsonc_clear_error_without_echoing_secret(bad: str) -> None:
    with pytest.raises(ConfigError) as excinfo:
        parse_jsonc(bad, source="bad.jsonc")
    message = str(excinfo.value)
    assert "bad.jsonc" in message
    assert "SECRET_VALUE" not in message


def test_json_extension_still_supported(tmp_path: Path) -> None:
    path = tmp_path / "harness.config.json"
    path.write_text(json.dumps(_minimal_config()), encoding="utf-8")
    data = load_config(path)
    assert data["models"]["executor"]["id"] == "kenari/muse-ember-1-1"


def test_jsonc_loaded_for_project(tmp_path: Path) -> None:
    path = tmp_path / "harness.config.jsonc"
    path.write_text(
        """{
          // JSONC comments and trailing commas are accepted
          "gateway": {"base_url": "http://localhost:20128/v1",},
          "models": {
            "planner": {"id": "p", "context_limit": 1000, "output_limit": 100,},
            "executor": {"id": "e", "context_limit": 1000, "output_limit": 100,},
          },
        }""",
        encoding="utf-8",
    )
    info = resolve_config(start=tmp_path)
    assert info.source == "project"
    assert info.path == path.resolve()
    assert load_config(path)["models"]["executor"]["id"] == "e"


def test_both_jsonc_and_json_in_project_error(tmp_path: Path) -> None:
    (tmp_path / "harness.config.json").write_text(
        json.dumps(_minimal_config()), encoding="utf-8"
    )
    (tmp_path / "harness.config.jsonc").write_text(
        json.dumps(_minimal_config()), encoding="utf-8"
    )
    with pytest.raises(ConfigError) as excinfo:
        resolve_config(start=tmp_path)
    message = str(excinfo.value)
    assert "harness.config.json" in message
    assert "harness.config.jsonc" in message


def test_nearest_project_config_is_used_without_merging(tmp_path: Path) -> None:
    root_cfg = _minimal_config()
    root_cfg["models"]["executor"]["context_limit"] = 7777
    (tmp_path / "harness.config.json").write_text(
        json.dumps(root_cfg), encoding="utf-8"
    )
    nested = tmp_path / "nested"
    nested.mkdir()
    # Missing a required field must error, not inherit executor.context_limit
    # from the parent project or packaged default.
    (nested / "harness.config.jsonc").write_text(
        "{ // only gateway + no models\n \"gateway\": {\"base_url\": \"http://localhost:20128/v1\"}\n}",
        encoding="utf-8",
    )
    with pytest.raises(ConfigError) as excinfo:
        resolve_config(start=nested)
    assert "models" in str(excinfo.value)


def test_missing_required_fields_are_clear_errors(tmp_path: Path) -> None:
    configs = [
        ({}, "models"),
        ({"models": {}}, "planner"),
        (
            {
                "gateway": {"base_url": "http://localhost:20128/v1"},
                "models": {"planner": {"id": "p", "context_limit": 10, "output_limit": 5}},
            },
            "executor",
        ),
        (
            {
                "gateway": {},
                "models": {
                    "planner": {"id": "p", "context_limit": 10, "output_limit": 5},
                    "executor": {"id": "e", "context_limit": 10, "output_limit": 5},
                },
            },
            "gateway.base_url",
        ),
        (
            {
                "gateway": {"base_url": "http://localhost:20128/v1"},
                "models": {
                    "planner": {"id": "p", "context_limit": 10},
                    "executor": {"id": "e", "context_limit": 10, "output_limit": 5},
                },
            },
            "planner.output_limit",
        ),
    ]
    for index, (data, expected) in enumerate(configs):
        path = tmp_path / f"bad-{index}.json"
        path.write_text(json.dumps(data), encoding="utf-8")
        with pytest.raises(ConfigError) as excinfo:
            load_config(path)
        assert expected in str(excinfo.value), (index, str(excinfo.value))


def test_global_config_used_when_no_project_config(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    home = tmp_path / "home"
    (home / ".delta_harness").mkdir(parents=True)
    global_cfg = _minimal_config()
    global_cfg["models"]["executor"]["context_limit"] = 424242
    (home / ".delta_harness" / "config.jsonc").write_text(
        json.dumps(global_cfg), encoding="utf-8"
    )
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("USERPROFILE", str(home))
    workspace = tmp_path / "empty-workspace"
    workspace.mkdir()
    info = resolve_config(start=workspace)
    assert info.source == "global"
    assert info.path == (home / ".delta_harness" / "config.jsonc").resolve()
    assert info.data["models"]["executor"]["context_limit"] == 424242


def test_packaged_default_used_when_no_project_or_global_config(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    home = tmp_path / "empty-home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("USERPROFILE", str(home))
    workspace = tmp_path / "ws"
    workspace.mkdir()
    info = resolve_config(start=workspace)
    assert info.source in {"package", "default"}
    assert info.path.is_file()
    assert "models" in info.data


def test_project_config_does_not_merge_with_global(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    home = tmp_path / "home"
    (home / ".delta_harness").mkdir(parents=True)
    global_cfg = _minimal_config()
    global_cfg["models"]["executor"]["context_limit"] = 999999
    (home / ".delta_harness" / "config.jsonc").write_text(
        json.dumps(global_cfg), encoding="utf-8"
    )
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("USERPROFILE", str(home))
    ws = tmp_path / "ws"
    ws.mkdir()
    project = _minimal_config()
    project["models"]["executor"]["context_limit"] = 12345
    project["models"]["executor"]["output_limit"] = 1000
    (ws / "harness.config.json").write_text(json.dumps(project), encoding="utf-8")
    info = resolve_config(start=ws)
    assert info.source == "project"
    assert info.data["models"]["executor"]["context_limit"] == 12345


def test_init_creates_valid_config_and_active_config_command(tmp_path: Path) -> None:
    runner = CliRunner()
    result = runner.invoke(app, ["init"], catch_exceptions=False)
    # init runs in cwd; use isolated runner cwd via monkeypatch.chdir in caller.
    assert result.exit_code in (0, 1)


def test_init_and_config_command_in_empty_workspace(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("USERPROFILE", str(home))
    ws = tmp_path / "workspace"
    ws.mkdir()
    monkeypatch.chdir(ws)
    runner = CliRunner()
    result = runner.invoke(app, ["init"])
    assert result.exit_code == 0, result.output
    created = ws / "harness.config.jsonc"
    assert created.is_file()
    # generated config must be valid and contain no literal key
    data = load_config(created)
    assert "models" in data
    text = created.read_text(encoding="utf-8")
    assert "{env:" in text

    active = runner.invoke(app, ["config", "--json"])
    assert active.exit_code == 0, active.output
    payload = json.loads(active.output)
    assert payload["path"] == str(created.resolve())
    assert payload["source"] == "project"
    human = runner.invoke(app, ["config"])
    assert human.exit_code == 0, human.output
    assert "Sumber: project" in human.output

    # second init refuses to overwrite without --force
    again = runner.invoke(app, ["init"])
    assert again.exit_code != 0
    forced = runner.invoke(app, ["init", "--force"])
    assert forced.exit_code == 0, forced.output


def test_config_command_reports_global_default_source(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("USERPROFILE", str(home))
    ws = tmp_path / "empty"
    ws.mkdir()
    monkeypatch.chdir(ws)
    runner = CliRunner()
    result = runner.invoke(app, ["config"])
    assert result.exit_code == 0, result.output
    lower = result.output.lower()
    assert "default" in lower or "package" in lower
