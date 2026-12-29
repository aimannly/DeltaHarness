"""Tests for v0.5 FR-21 mode switcher and FR-22 workflow runner/validator.

Sandbox OS and network allowlist are explicitly deferred in this phase, so
workflow mode must stay inactive and fail closed instead of faking isolation.
"""

from __future__ import annotations

import sqlite3
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from typer.testing import CliRunner

from delta_harness import modes, workflow
from delta_harness.cli import HarnessSession, app, run_session
from delta_harness.compiler.vault import LocalTokenVault
from delta_harness.config import load_config
from delta_harness.ledger import db
from delta_harness.router import UsageMetrics
from delta_harness.tools.base import ToolError
from delta_harness.tools.schemas import LOCKED_TOOL_NAMES

CONFIG_PATH = Path(__file__).resolve().parents[1] / "harness.config.json"


class _FakeClient:
    def __init__(self, content: str = "ok") -> None:
        self.content = content
        self.calls: list[dict[str, Any]] = []

    async def chat(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        return SimpleNamespace(
            content=self.content,
            tool_calls=None,
            usage=UsageMetrics(
                input_tokens=100,
                cached_tokens=0,
                output_tokens=10,
                usage_status="exact",
                t_miss=100,
            ),
        )

    async def aclose(self) -> None:
        return None


def _make_session(
    tmp_path: Path,
    *,
    session_id: str = "S-mode",
    mode: str | None = None,
    content: str = "ok",
) -> tuple[HarnessSession, _FakeClient]:
    ws = tmp_path / "ws"
    ws.mkdir(parents=True, exist_ok=True)
    (ws / "sample.py").write_text("def add(a, b):\n    return a + b\n", encoding="utf-8")
    client = _FakeClient(content)
    session = HarnessSession(
        config=load_config(CONFIG_PATH),
        config_path=CONFIG_PATH,
        workspace=ws,
        interactive=True,
        client=client,
        ledger_path=tmp_path / "ledger.db",
        usage_db_path=tmp_path / "usage.db",
        session_id=session_id,
        mode=mode,
    )
    return session, client


def _session_mode(path: Path, session_id: str) -> str:
    conn = sqlite3.connect(path)
    try:
        row = conn.execute(
            "SELECT active_mode FROM sessions WHERE session_id = ?",
            (session_id,),
        ).fetchone()
    finally:
        conn.close()
    assert row is not None
    return str(row[0])


def test_mode_command_lists_modes_and_workflow_stays_inactive(
    tmp_path: Path,
) -> None:
    session, _client = _make_session(tmp_path, session_id="S-mode-list")
    try:
        listing = session.process_command("/mode")
        assert listing is not None
        assert "coding" in listing
        assert "workflow" in listing
        assert "multi-agent" in listing
        assert "coding" in listing.lower()
        lowered = listing.lower()
        assert "nonaktif" in lowered
        assert "sandbox" in lowered
        assert "allowlist" in lowered

        rejected = session.process_command("/mode workflow")
        assert rejected is not None
        lowered = rejected.lower()
        assert "workflow" in lowered
        assert "nonaktif" in lowered
        assert "sandbox" in lowered
        assert "allowlist" in lowered
        assert session.active_mode == "coding"
        assert _session_mode(tmp_path / "ledger.db", "S-mode-list") == "coding"
        rows = session.conn.execute(
            "SELECT * FROM epoch_snapshots WHERE session_id = ? "
            "AND flush_reason = 'mode_switch'",
            ("S-mode-list",),
        ).fetchall()
        assert rows == []

        unknown = session.process_command("/mode ngawur")
        assert unknown is not None
        assert "tidak dikenal" in unknown.lower()
        assert session.active_mode == "coding"
    finally:
        session.close()


def test_mode_switch_multi_agent_flushes_epoch_and_isolates_tools(
    tmp_path: Path,
) -> None:
    session, _client = _make_session(tmp_path, session_id="S-mode-switch")
    try:
        assert session.process_message("halo") == "ok"
        old_prompt = session.system_prompt
        old_tools = [
            item["function"]["name"] for item in session.tool_schemas
        ]
        assert tuple(old_tools) == LOCKED_TOOL_NAMES
        old_hash = session.pinned_prefix_hash
        old_epoch = session._current_epoch()

        switched = session.process_command("/mode multi-agent")
        assert switched is not None
        lowered = switched.lower()
        assert "multi-agent" in lowered
        assert "mode_switch" in lowered
        assert session.active_mode == "multi-agent"
        assert _session_mode(
            tmp_path / "ledger.db", "S-mode-switch"
        ) == "multi-agent"
        assert session.system_prompt != old_prompt
        assert "multi-agent" in session.system_prompt.lower()
        visible = [
            item["function"]["name"] for item in session.tool_schemas
        ]
        assert tuple(visible) == tuple(modes.MULTI_AGENT_TOOL_NAMES)
        assert "read_file" not in visible
        assert session.pinned_prefix_hash != old_hash
        assert session._current_epoch() > old_epoch

        rows = session.conn.execute(
            "SELECT lane, mode_at_epoch, flush_reason, pinned_prefix_hash "
            "FROM epoch_snapshots WHERE session_id = ? "
            "AND flush_reason = 'mode_switch' ORDER BY lane",
            ("S-mode-switch",),
        ).fetchall()
        assert {str(row["lane"]) for row in rows} == {"planner", "executor"}
        for row in rows:
            assert row["mode_at_epoch"] == "multi-agent"
            lane = str(row["lane"])
            assert row["pinned_prefix_hash"] == session._lane_states[
                lane
            ].pinned_prefix_hash

        with pytest.raises(ToolError) as excinfo:
            __import__("delta_harness.cli", fromlist=["execute_tool_call"]).execute_tool_call(
                "read_file",
                {"path": "sample.py"},
                path_guard=session.path_guard,
                vault=session.vault,
                conn=session.conn,
                session_id=session.session_id,
                config=session.config,
                workspace=session.workspace,
                confirm_fn=None,
                mode=session.active_mode,
            )
        assert excinfo.value.code == "mode_forbidden"

        with pytest.raises(ToolError) as excinfo_spawn:
            __import__("delta_harness.cli", fromlist=["execute_tool_call"]).execute_tool_call(
                "spawn_subagent",
                {"task": "x"},
                path_guard=session.path_guard,
                vault=session.vault,
                conn=session.conn,
                session_id=session.session_id,
                config=session.config,
                workspace=session.workspace,
                confirm_fn=None,
                mode=session.active_mode,
            )
        assert excinfo_spawn.value.code == "not_implemented"

        # Switching back restores coding tools and flushes again.
        back = session.process_command("/mode coding")
        assert back is not None
        assert "coding" in back.lower()
        assert session.active_mode == "coding"
        assert _session_mode(
            tmp_path / "ledger.db", "S-mode-switch"
        ) == "coding"
        assert tuple(
            item["function"]["name"] for item in session.tool_schemas
        ) == LOCKED_TOOL_NAMES
        assert session.system_prompt == old_prompt
        assert session.pinned_prefix_hash == old_hash
        coding_rows = session.conn.execute(
            "SELECT mode_at_epoch FROM epoch_snapshots "
            "WHERE session_id = ? AND flush_reason = 'mode_switch' "
            "AND mode_at_epoch = 'coding'",
            ("S-mode-switch",),
        ).fetchall()
        assert len(coding_rows) == 2
    finally:
        session.close()


def test_mode_switch_multi_agent_persists_and_resumes_with_isolated_tools(
    tmp_path: Path,
) -> None:
    session, client = _make_session(tmp_path, session_id="S-mode-resume")
    try:
        assert session.process_command("/mode multi-agent") is not None
        assert session.active_mode == "multi-agent"
        assert session.process_message("halo") == "ok"
        assert client.calls[-1]["execution_mode"] == "multi-agent"
        assert "execution_mode" in client.calls[-1]
    finally:
        session.close()

    resumed, resumed_client = _make_session(
        tmp_path, session_id="S-mode-resume"
    )
    try:
        assert resumed.active_mode == "multi-agent"
        assert "read_file" not in resumed.tool_schemas
        assert resumed.process_message("lanjut") == "ok"
        assert resumed_client.calls[-1]["execution_mode"] == "multi-agent"
    finally:
        resumed.close()


def test_workflow_mode_unavailable_for_session_run_session_and_cli(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    status = workflow.workflow_runtime_status()
    assert status.available is False
    assert "sandbox" in status.reason.lower()
    assert "allowlist" in status.reason.lower()
    assert status.sandbox != "available"
    assert status.network_allowlist != "available"

    with pytest.raises(workflow.WorkflowUnavailableError) as excinfo:
        _make_session(tmp_path, session_id="S-wf-init", mode="workflow")
    lowered = str(excinfo.value).lower()
    assert "workflow" in lowered
    assert "nonaktif" in lowered
    assert "sandbox" in lowered

    from io import StringIO
    from rich.console import Console

    console = Console(file=StringIO(), width=200, color_system=None)
    code, _ = run_session(
        prompt="halo",
        config_path=CONFIG_PATH,
        workspace=tmp_path / "ws",
        client=_FakeClient(),
        console=console,
        session_id="S-wf-run",
        ledger_path=tmp_path / "ledger.db",
        usage_db_path=tmp_path / "usage.db",
        mode="workflow",
    )
    printed = console.file.getvalue().lower()
    assert code == 1
    assert "workflow" in printed
    assert "nonaktif" in printed
    assert "sandbox" in printed
    assert "allowlist" in printed

    runner = CliRunner()
    result = runner.invoke(
        app,
        [
            "--mode",
            "workflow",
            "--non-interactive",
            "--config",
            str(CONFIG_PATH),
        ],
    )
    assert result.exit_code == 1
    assert "workflow" in result.output.lower()
    assert "nonaktif" in result.output.lower()


def test_mode_tool_schemas_are_isolated_and_filterable() -> None:
    coding = modes.mode_tool_schemas("coding")
    workflow_schemas = modes.mode_tool_schemas("workflow")
    multi = modes.mode_tool_schemas("multi-agent")
    coding_names = tuple(
        str(item["function"]["name"]) for item in coding
    )
    workflow_names = tuple(
        str(item["function"]["name"]) for item in workflow_schemas
    )
    multi_names = tuple(str(item["function"]["name"]) for item in multi)
    assert coding_names == LOCKED_TOOL_NAMES
    assert workflow_names == tuple(modes.WORKFLOW_TOOL_NAMES)
    assert multi_names == tuple(modes.MULTI_AGENT_TOOL_NAMES)
    assert "http_request" in workflow_names
    assert "transform_json" in workflow_names
    assert "read_file" not in workflow_names
    assert "spawn_subagent" in multi_names
    assert "read_file" not in multi_names
    filtered = modes.mode_tool_schemas(
        "workflow", denied={"http_request"}
    )
    assert "http_request" not in [
        item["function"]["name"] for item in filtered
    ]
    assert modes.normalize_mode("multi_agent") == "multi-agent"
    with pytest.raises(modes.ModeError):
        modes.normalize_mode("tidak-ada")


def test_strict_schema_validator_rejects_invalid_json_and_values() -> None:
    schema = {
        "type": "object",
        "properties": {
            "name": {
                "type": "string",
                "minLength": 2,
                "pattern": "^[a-z]+$",
            },
            "count": {"type": "integer", "minimum": 1},
            "kind": {"enum": ["a", "b"]},
            "tags": {
                "type": "array",
                "items": {"type": "string"},
                "uniqueItems": True,
            },
            "nested": {
                "type": "object",
                "properties": {"ok": {"type": "boolean"}},
                "required": ["ok"],
                "additionalProperties": False,
            },
        },
        "required": ["name", "count"],
        "additionalProperties": False,
    }
    valid = {
        "name": "alpha",
        "count": 2,
        "kind": "a",
        "tags": ["x", "y"],
        "nested": {"ok": True},
    }
    assert workflow.strict_validate_json(valid, schema) == []
    workflow.validate_json_output(valid, schema)

    invalid = {
        "name": "A1",
        "count": True,
        "kind": "z",
        "tags": ["x", "x"],
        "nested": {"ok": True, "extra": 1},
        "unknown": 1,
    }
    errors = workflow.strict_validate_json(invalid, schema)
    joined = "\n".join(errors)
    assert "$.name" in joined
    assert "$.count" in joined
    assert "$.kind" in joined
    assert "$.tags" in joined
    assert "$.nested.extra" in joined
    assert "$.unknown" in joined
    with pytest.raises(workflow.WorkflowValidationError) as excinfo:
        workflow.strict_validate_or_raise(invalid, schema)
    assert "$.count" in str(excinfo.value)

    assert workflow.parse_strict_json('{"a": 1}') == {"a": 1}
    for bad in (
        '{"a": NaN}',
        '{"a": Infinity}',
        '{"a": 1, "a": 2}',
        "```json\n{\"a\": 1}\n```",
        "not json",
        '["x",]',
    ):
        with pytest.raises(workflow.WorkflowValidationError):
            workflow.parse_strict_json(bad)

    # Strict objects reject unknown keys when additionalProperties is absent.
    strict_errors = workflow.strict_validate_json(
        {"a": 1, "extra": 2},
        {"type": "object", "properties": {"a": {"type": "integer"}}},
    )
    assert any("extra" in item for item in strict_errors)

    # Non-finite numbers are invalid even when passed as Python objects.
    assert workflow.strict_validate_json(
        float("nan"), {"type": "number"}
    )
    assert workflow.strict_validate_json(
        True, {"type": "integer"}
    )


def test_workflow_definition_parser_and_runner_fail_closed_without_sandbox(
    tmp_path: Path,
) -> None:
    schema = {
        "type": "object",
        "properties": {"ok": {"type": "boolean"}},
        "required": ["ok"],
        "additionalProperties": False,
    }
    definition = workflow.parse_workflow_definition(
        {
            "name": "demo",
            "steps": [
                {
                    "id": "step-1",
                    "tool": "transform_json",
                    "output_schema": schema,
                    "max_attempts": 2,
                }
            ],
        }
    )
    assert definition.name == "demo"
    assert definition.steps[0].step_id == "step-1"
    assert definition.steps[0].max_attempts == 2
    with pytest.raises(workflow.WorkflowError):
        workflow.parse_workflow_definition(
            {
                "name": "bad",
                "steps": [
                    {
                        "id": "dup",
                        "output_schema": schema,
                    },
                    {
                        "id": "dup",
                        "output_schema": schema,
                    },
                ],
            }
        )
    with pytest.raises(workflow.WorkflowError):
        workflow.parse_workflow_definition(
            {"name": "bad", "steps": [{"id": "x"}]}
        )

    db.init_ledger_db(tmp_path / "ledger.db")
    conn = db.connect(tmp_path / "ledger.db")
    try:
        db.insert_session(
            conn,
            session_id="S-wf",
            pinned_prefix_hash="hash",
            active_mode="coding",
        )
        conn.commit()
        vault = LocalTokenVault(
            include_repo_git_shas=False, include_lockfile_hashes=False
        )
        called: list[str] = []

        def executor(step: Any, attempt: int, context: dict[str, Any]) -> Any:
            called.append(step.step_id)
            return {"ok": True}

        runner = workflow.WorkflowRunner(
            conn=conn,
            session_id="S-wf",
            definition=definition,
            vault=vault,
            executor=executor,
        )
        with pytest.raises(workflow.WorkflowUnavailableError) as excinfo:
            runner.run()
        assert "sandbox" in str(excinfo.value).lower()
        assert called == []
        rows = conn.execute(
            "SELECT * FROM workflow_steps WHERE session_id = ?",
            ("S-wf",),
        ).fetchall()
        assert rows == []
    finally:
        conn.close()


def test_workflow_runner_validates_retries_aborts_and_scrubs_db(
    tmp_path: Path,
) -> None:
    schema = {
        "type": "object",
        "properties": {
            "ok": {"type": "boolean"},
            "note": {"type": "string"},
        },
        "required": ["ok"],
        "additionalProperties": False,
    }
    definition = workflow.parse_workflow_definition(
        {
            "name": "validated",
            "steps": [
                {
                    "id": "retry-step",
                    "output_schema": schema,
                    "max_attempts": 3,
                },
                {
                    "id": "final-step",
                    "output_schema": schema,
                    "max_attempts": 1,
                },
            ],
        }
    )
    db.init_ledger_db(tmp_path / "ledger.db")
    conn = db.connect(tmp_path / "ledger.db")
    try:
        db.insert_session(
            conn,
            session_id="S-wf-ok",
            pinned_prefix_hash="hash",
            active_mode="coding",
        )
        conn.commit()
        vault = LocalTokenVault(
            include_repo_git_shas=False, include_lockfile_hashes=False
        )
        secret = "sk-dummy-workflow-secret-1234567890"
        status = workflow.WorkflowRuntimeStatus(
            available=True,
            reason="uji",
            sandbox="uji",
            network_allowlist="uji",
        )
        attempts: dict[str, int] = {}
        contexts: list[dict[str, Any]] = []

        def executor(step: Any, attempt: int, context: dict[str, Any]) -> Any:
            attempts[step.step_id] = attempts.get(step.step_id, 0) + 1
            contexts.append(dict(context))
            if step.step_id == "retry-step":
                if attempt == 1:
                    return "{bukan json"
                return f'{{"ok": true, "note": "api_key={secret}"}}'
            return {"ok": True}

        runner = workflow.WorkflowRunner(
            conn=conn,
            session_id="S-wf-ok",
            definition=definition,
            vault=vault,
            executor=executor,
            runtime_status=status,
        )
        result = runner.run()
        assert result.status == "passed"
        assert tuple(result.outputs) == ("retry-step", "final-step")
        assert result.outputs["retry-step"]["ok"] is True
        assert "[SEC_" in result.outputs["retry-step"]["note"]
        assert attempts == {"retry-step": 2, "final-step": 1}
        assert len(contexts) == 3
        rows = conn.execute(
            "SELECT step_id, attempt, status, output_json, validation_errors "
            "FROM workflow_steps WHERE session_id = ? ORDER BY step_run_id",
            ("S-wf-ok",),
        ).fetchall()
        assert [(r["step_id"], r["attempt"], r["status"]) for r in rows] == [
            ("retry-step", 1, "schema_failed"),
            ("retry-step", 2, "passed"),
            ("final-step", 1, "passed"),
        ]
        dumped = "\n".join(
            str(r["output_json"] or "") + str(r["validation_errors"] or "")
            for r in rows
        )
        assert secret not in dumped
        assert "[SEC_" in dumped

        # Invalid output on every attempt is rejected and aborts the workflow.
        bad_definition = workflow.parse_workflow_definition(
            {
                "name": "invalid",
                "steps": [
                    {
                        "id": "bad-step",
                        "output_schema": schema,
                        "max_attempts": 2,
                    },
                    {
                        "id": "never-step",
                        "output_schema": schema,
                    },
                ],
            }
        )
        db.insert_session(
            conn,
            session_id="S-wf-bad",
            pinned_prefix_hash="hash",
            active_mode="coding",
        )
        conn.commit()
        ran: list[str] = []

        def bad_executor(step: Any, attempt: int, context: dict[str, Any]) -> Any:
            ran.append(step.step_id)
            return {"ok": "salah", "extra": 1}

        bad_runner = workflow.WorkflowRunner(
            conn=conn,
            session_id="S-wf-bad",
            definition=bad_definition,
            vault=vault,
            executor=bad_executor,
            runtime_status=status,
        )
        with pytest.raises(workflow.WorkflowValidationError) as excinfo:
            bad_runner.run()
        assert "bad-step" in str(excinfo.value)
        assert ran == ["bad-step", "bad-step"]
        bad_rows = conn.execute(
            "SELECT attempt, status FROM workflow_steps "
            "WHERE session_id = ? ORDER BY step_run_id",
            ("S-wf-bad",),
        ).fetchall()
        assert [(int(r["attempt"]), r["status"]) for r in bad_rows] == [
            (1, "schema_failed"),
            (2, "schema_failed"),
        ]

        # Executor exception records aborted and stops.
        db.insert_session(
            conn,
            session_id="S-wf-abort",
            pinned_prefix_hash="hash",
            active_mode="coding",
        )
        conn.commit()
        abort_definition = workflow.parse_workflow_definition(
            {"name": "abort", "steps": [{"id": "boom", "output_schema": schema}]}
        )

        def exploding(step: Any, attempt: int, context: dict[str, Any]) -> Any:
            raise RuntimeError("ledakan")

        abort_runner = workflow.WorkflowRunner(
            conn=conn,
            session_id="S-wf-abort",
            definition=abort_definition,
            vault=vault,
            executor=exploding,
            runtime_status=status,
        )
        with pytest.raises(workflow.WorkflowExecutionError):
            abort_runner.run()
        aborted = conn.execute(
            "SELECT status, validation_errors FROM workflow_steps "
            "WHERE session_id = ?",
            ("S-wf-abort",),
        ).fetchone()
        assert aborted is not None
        assert aborted["status"] == "aborted"
        assert "ledakan" in str(aborted["validation_errors"])
    finally:
        conn.close()


def test_workflow_step_db_helpers_require_scrubbed_text(
    tmp_path: Path,
) -> None:
    db.init_ledger_db(tmp_path / "ledger.db")
    conn = db.connect(tmp_path / "ledger.db")
    try:
        db.insert_session(
            conn,
            session_id="S-db-wf",
            pinned_prefix_hash="hash",
            active_mode="coding",
        )
        conn.commit()
        with pytest.raises(TypeError):
            db.insert_workflow_step(
                conn,
                session_id="S-db-wf",
                workflow_name="wf",
                step_id="s1",
                status="passed",
                output_json="raw string",  # type: ignore[arg-type]
            )
        vault = LocalTokenVault(
            include_repo_git_shas=False, include_lockfile_hashes=False
        )
        scrubbed = vault.scrub('{"ok": true}')
        step_run_id = db.insert_workflow_step(
            conn,
            session_id="S-db-wf",
            workflow_name="wf",
            step_id="s1",
            status="running",
        )
        assert step_run_id > 0
        with pytest.raises(TypeError):
            db.update_workflow_step(
                conn,
                step_run_id,
                status="passed",
                validation_errors="raw error",  # type: ignore[arg-type]
            )
        db.update_workflow_step(
            conn,
            step_run_id,
            status="passed",
            output_json=scrubbed,
        )
        conn.commit()
        row = conn.execute(
            "SELECT status, output_json FROM workflow_steps "
            "WHERE step_run_id = ?",
            (step_run_id,),
        ).fetchone()
        assert row["status"] == "passed"
        assert row["output_json"] == '{"ok": true}'
    finally:
        conn.close()
