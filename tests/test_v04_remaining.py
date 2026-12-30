"""Tests for remaining v0.4 scope: dual-lane, plans, escalation, handoff,
explore, learnings and custom vault patterns."""

from __future__ import annotations

import copy
import json
from io import StringIO
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from rich.console import Console

from delta_harness.cli import HarnessSession, execute_tool_call
from delta_harness.compiler.vault import LocalTokenVault
from delta_harness.config import load_config
from delta_harness.ledger import db
from delta_harness.router import UsageMetrics
from delta_harness.tools import LOCKED_TOOL_NAMES, ToolError

CONFIG_PATH = Path(__file__).resolve().parent / "fixtures" / "harness.config.json"
GHP = "ghp_" + "A1b2C3d4E5f6G7h8I9j0K1l2M3n4O5p6Q7r8"
EXACT_USAGE = UsageMetrics(
    input_tokens=1000,
    cached_tokens=400,
    cache_write_tokens=0,
    output_tokens=100,
    usage_status="exact",
    t_miss=600,
)


class FakeClient:
    def __init__(self, responses: list[Any]) -> None:
        self._responses = list(responses)
        self.calls: list[dict[str, Any]] = []

    async def chat(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        if not self._responses:
            raise AssertionError("unexpected extra chat call")
        item = self._responses.pop(0)
        if isinstance(item, BaseException):
            raise item
        return item

    async def aclose(self) -> None:
        return None


def make_result(
    content: str = "",
    *,
    tool_calls: list[dict[str, Any]] | None = None,
    usage: UsageMetrics = EXACT_USAGE,
) -> SimpleNamespace:
    return SimpleNamespace(content=content, tool_calls=tool_calls, usage=usage)


def make_tool_call(call_id: str, name: str, arguments: Any) -> dict[str, Any]:
    return {
        "id": call_id,
        "type": "function",
        "function": {
            "name": name,
            "arguments": (
                arguments if isinstance(arguments, str) else json.dumps(arguments)
            ),
        },
    }


def make_session(
    tmp_path: Path,
    client: Any,
    *,
    workspace: Path | None = None,
    config: dict[str, Any] | None = None,
    interactive: bool = True,
    confirm_fn: Any = None,
    session_id: str = "S-v04",
    **kwargs: Any,
) -> tuple[HarnessSession, Path, StringIO]:
    ws = workspace if workspace is not None else tmp_path / "ws"
    ws.mkdir(parents=True, exist_ok=True)
    stream = StringIO()
    console = Console(file=stream, width=220, force_terminal=False, color_system=None)
    session = HarnessSession(
        config=config if config is not None else load_config(CONFIG_PATH),
        config_path=CONFIG_PATH,
        workspace=ws,
        client=client,
        console=console,
        interactive=interactive,
        confirm_fn=confirm_fn,
        session_id=session_id,
        ledger_path=kwargs.pop("ledger_path", tmp_path / "ledger.db"),
        usage_db_path=kwargs.pop("usage_db_path", tmp_path / "usage.db"),
        **kwargs,
    )
    return session, ws, stream


def test_dual_lane_model_binding_swap_and_model_swap_flush(tmp_path: Path) -> None:
    fake = FakeClient([make_result("ok")])
    session, _, _ = make_session(tmp_path, fake, session_id="S-lanes")
    try:
        info = session.lane_binding_info()
        assert info["planner"]["model_id"] == "kenari/deepseek-v4-1-flash-1214"
        assert info["executor"]["model_id"] == "kenari/test-executor"
        executor_hash = info["executor"]["pinned_prefix_hash"]
        executor_epoch = session.conn.execute(
            "SELECT COALESCE(MAX(epoch_number), 0) FROM epoch_snapshots "
            "WHERE session_id = ? AND lane = 'executor'",
            (session.session_id,),
        ).fetchone()[0]

        assert session.process_command("/planner custom/planner-x") is not None
        info = session.lane_binding_info()
        assert info["planner"]["model_id"] == "custom/planner-x"
        assert info["executor"]["model_id"] == "kenari/test-executor"
        assert info["executor"]["pinned_prefix_hash"] == executor_hash
        assert (
            session.conn.execute(
                "SELECT COALESCE(MAX(epoch_number), 0) FROM epoch_snapshots "
                "WHERE session_id = ? AND lane = 'executor'",
                (session.session_id,),
            ).fetchone()[0]
            == executor_epoch
        )
        swap_row = session.conn.execute(
            "SELECT lane, flush_reason, pinned_prefix_hash FROM epoch_snapshots "
            "WHERE session_id = ? AND flush_reason = 'model_swap'",
            (session.session_id,),
        ).fetchall()
        assert [row["lane"] for row in swap_row] == ["planner"]
        assert swap_row[0]["pinned_prefix_hash"] == info["planner"]["pinned_prefix_hash"]

        # Switching active lane uses that lane's role/prefix; chat passes the
        # custom model only for the changed lane.
        assert session.process_command("/plan") is not None
        assert session.active_role == "planner"
        assert session.process_message("rencanakan") == "ok"
        assert fake.calls[0]["role"] == "planner"
        assert fake.calls[0]["lane"] == "planner"
        assert fake.calls[0]["model"] == "custom/planner-x"

        session.activate_executor()
        fake._responses.append(make_result("ok2"))
        assert session.process_message("kerjakan") == "ok2"
        assert fake.calls[1]["role"] == "executor"
        assert "model" not in fake.calls[1]
    finally:
        session.close()


def test_planner_read_only_schema_runtime_and_plan_artifact(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    (ws / "src").mkdir(parents=True)
    (ws / "src" / "app.py").write_text("def target():\n    return 1\n", encoding="utf-8")
    (ws / "notes.txt").write_text("PLANNER_EXPLORATION_ONLY_MARKER\n", encoding="utf-8")
    plan_body = (
        "PLAN-01\nTujuan: ubah target\nTarget files: src/app.py\n"
        "Langkah atomik:\n1. edit target\nPerintah verifikasi: pytest\nRisiko: rendah"
    )
    fake = FakeClient(
        [
            make_result(
                tool_calls=[
                    make_tool_call(
                        "p1", "ripgrep", {"pattern": "PLANNER_EXPLORATION_ONLY_MARKER"}
                    )
                ]
            ),
            make_result(plan_body),
            make_result("executor done"),
        ]
    )
    session, _, stream = make_session(tmp_path, fake, workspace=ws, session_id="S-plan")
    try:
        # Runtime read-only enforcement before confirmation.
        prompts: list[str] = []
        with __import__("pytest").raises(ToolError) as excinfo:
            execute_tool_call(
                "write_file",
                {"path": "should_not_exist.txt", "content": "x"},
                path_guard=session.path_guard,
                vault=session.vault,
                conn=session.conn,
                session_id=session.session_id,
                config=session.config,
                workspace=ws,
                confirm_fn=lambda prompt: prompts.append(prompt) or True,
                lane="planner",
            )
        assert excinfo.value.code == "planner_read_only"
        assert prompts == []
        assert not (ws / "should_not_exist.txt").exists()
        with __import__("pytest").raises(ToolError) as excinfo2:
            execute_tool_call(
                "read_zoom",
                {"path": "src/app.py", "level": "L3"},
                path_guard=session.path_guard,
                vault=session.vault,
                conn=session.conn,
                session_id=session.session_id,
                config=session.config,
                workspace=ws,
                confirm_fn=None,
                lane="planner",
            )
        assert excinfo2.value.code == "planner_read_only"

        session.process_command("/plan")
        assert session.active_role == "planner"
        assert [s["function"]["name"] for s in session.tool_schemas] == [
            "inspect_receipt",
            "rehydrate_ref",
            "read_zoom",
            "ripgrep",
        ]
        read_zoom_schema = next(
            s for s in session.tool_schemas if s["function"]["name"] == "read_zoom"
        )
        assert read_zoom_schema["function"]["parameters"]["properties"]["level"].get(
            "enum"
        ) == ["L0", "L1", "L2"]

        response = session.process_message("rencanakan perubahan")
        assert response == plan_body
        # Only the Planner call loop happened; Executor was not invoked.
        assert len(fake.calls) == 2
        assert all(call["role"] == "planner" for call in fake.calls)
        planner_tools = [s["function"]["name"] for s in fake.calls[0]["tools"]]
        assert planner_tools == ["inspect_receipt", "rehydrate_ref", "read_zoom", "ripgrep"]
        # Plan shown in TUI and persisted scrubbed.
        assert "PLAN-01" in stream.getvalue()
        row = session.conn.execute(
            "SELECT * FROM plan_artifacts WHERE session_id = ?",
            (session.session_id,),
        ).fetchone()
        assert row["plan_id"] == "PLAN-01"
        assert row["version"] == 1
        assert row["status"] == "draft"
        assert json.loads(row["target_files_json"]) == ["src/app.py"]
        assert row["token_estimate"] <= 800

        # Approval gate: /build runs Executor with only approved plan + target.
        assert "executor done" in session.process_command("/build")
        assert len(fake.calls) == 3
        executor_call = fake.calls[2]
        assert executor_call["role"] == "executor"
        assert executor_call["lane"] == "executor"
        executor_messages = json.dumps(executor_call["messages"], ensure_ascii=False)
        assert "PLAN-01" in executor_messages
        assert "def target" in executor_messages
        assert "PLANNER_EXPLORATION_ONLY_MARKER" not in executor_messages
        completed = session.conn.execute(
            "SELECT status FROM plan_artifacts WHERE session_id = ? AND plan_id = 'PLAN-01'",
            (session.session_id,),
        ).fetchone()
        assert completed["status"] == "completed"
    finally:
        session.close()


def test_plan_truncation_revision_cancel_and_noninteractive_build_refusal(
    tmp_path: Path,
) -> None:
    long_plan = "PLAN-01\nTarget files: app.py\n" + ("x" * 10_000)
    fake = FakeClient(
        [
            make_result(long_plan),
            make_result("PLAN-01 revised v2\nTarget files: app.py\nnew steps"),
        ]
    )
    session, _, _ = make_session(tmp_path, fake, session_id="S-rev")
    try:
        session.process_command("/plan")
        session.process_message("goal")
        row = session.conn.execute(
            "SELECT plan_markdown_scrubbed, token_estimate FROM plan_artifacts "
            "WHERE session_id = ? AND plan_id = 'PLAN-01' AND version = 1",
            (session.session_id,),
        ).fetchone()
        assert len(row["plan_markdown_scrubbed"]) <= 800 * 4
        assert row["token_estimate"] <= 800

        session.process_command("/revise pakai pendekatan lain")
        rows = session.conn.execute(
            "SELECT version, status, user_feedback_scrubbed FROM plan_artifacts "
            "WHERE session_id = ? AND plan_id = 'PLAN-01' ORDER BY version",
            (session.session_id,),
        ).fetchall()
        assert [(r["version"], r["status"]) for r in rows] == [
            (1, "superseded"),
            (2, "draft"),
        ]
        assert "pendekatan lain" in rows[1]["user_feedback_scrubbed"]
        assert len(fake.calls) == 2  # no Executor call on revision

        session.interactive = False
        refused = session.process_message("/build")
        assert "ditolak" in refused.lower() or "non-interaktif" in refused.lower()
        assert len(fake.calls) == 2

        cancelled = session.process_command("/cancel")
        assert "dibatalkan" in cancelled.lower()
        latest = session.conn.execute(
            "SELECT status FROM plan_artifacts WHERE session_id = ? AND version = 2",
            (session.session_id,),
        ).fetchone()
        assert latest["status"] == "cancelled"
        assert len(fake.calls) == 2
    finally:
        session.close()


def test_escalation_after_two_errors_reapproval_and_third_stops(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    (ws / "src").mkdir(parents=True)
    (ws / "src" / "app.py").write_text("def target():\n    return 1\n", encoding="utf-8")
    failing = [make_tool_call("f-1", "read_file", {"path": "missing.txt"})]
    fake = FakeClient(
        [
            make_result("PLAN-01\nTarget files: src/app.py\nLangkah: edit\nVerifikasi: pytest\nRisiko: rendah"),  # planner initial
            make_result(tool_calls=failing),  # executor error #1
            make_result(tool_calls=failing),  # executor error #2 -> escalate
            make_result("PLAN-01 v2\nTarget files: src/app.py\nLangkah revisi"),  # planner revision
            make_result(tool_calls=failing),  # executor error #3 -> loop guard stop
        ]
    )
    session, _, stream = make_session(tmp_path, fake, workspace=ws, session_id="S-esc")
    try:
        session.process_command("/plan")
        session.process_message("kerjakan target")
        assert len(fake.calls) == 1
        plan_rows = session.conn.execute(
            "SELECT version, status FROM plan_artifacts WHERE session_id = ? "
            "ORDER BY version",
            (session.session_id,),
        ).fetchall()
        assert [(r["version"], r["status"]) for r in plan_rows] == [(1, "draft")]

        msg = session.process_command("/build")
        assert "Eskalasi #1" in msg
        assert len(fake.calls) == 4
        assert fake.calls[3]["role"] == "planner"
        escalation_package = json.dumps(
            fake.calls[3]["messages"], ensure_ascii=False
        )
        assert "PLAN-01" in escalation_package
        assert "missing.txt" in escalation_package or "read_error" in escalation_package
        plan_rows = session.conn.execute(
            "SELECT version, status FROM plan_artifacts WHERE session_id = ? "
            "ORDER BY version",
            (session.session_id,),
        ).fetchall()
        assert [(r["version"], r["status"]) for r in plan_rows] == [
            (1, "superseded"),
            (2, "draft"),
        ]
        task = session.conn.execute(
            "SELECT status, escalation_count FROM tasks WHERE task_id = ?",
            (session.task_id,),
        ).fetchone()
        assert task["escalation_count"] == 1
        assert task["status"] == "paused"
        assert plan_rows[-1]["status"] == "draft"  # re-approval required

        stop = session.process_command("/build")
        assert stop.startswith("Loop Guard:")
        assert len(fake.calls) == 5  # no extra planner call; third failure stops
        assert session.last_turn_failed is True
        task_after = session.conn.execute(
            "SELECT status, escalation_count FROM tasks WHERE task_id = ?",
            (session.task_id,),
        ).fetchone()
        assert task_after["status"] == "paused"
        assert task_after["escalation_count"] == 1
    finally:
        session.close()


def test_handoff_calls_worker_free_and_overwrites_bounded_checkpoint(
    tmp_path: Path,
) -> None:
    fake = FakeClient([make_result("hasil kerja"), make_result("ringkasan berikutnya")])
    session, ws, _ = make_session(tmp_path, fake, session_id="S-hand")
    try:
        assert session.process_message(f"kerjakan {GHP}") == "hasil kerja"
        checkpoint = ws / "AGENTS_CHECKPOINT.md"
        checkpoint.write_text("OLD_CHECKPOINT_CONTENT\n", encoding="utf-8")
        assert len(fake.calls) == 1  # normal task completion adds no worker call

        worker_blocks = (
            "## Goal Aktif\nKerjakan tugas\n"
            "## Selesai/Terverifikasi\n- hasil kerja\n"
            "## Blocker\n- (tidak ada)\n"
            "## File Tersentuh\n- note.txt L1-5\n"
            "## Next Exact Step\nLanjutkan verifikasi\n"
        )
        fake._responses.clear()
        fake._responses.append(make_result(worker_blocks))
        result = session.process_command("/handoff")
        assert "AGENTS_CHECKPOINT.md" in result
        assert len(fake.calls) == 2
        worker_call = fake.calls[1]
        assert worker_call["role"] == "worker_free"
        assert worker_call.get("tools") is None
        stored = checkpoint.read_text(encoding="utf-8")
        assert "OLD_CHECKPOINT_CONTENT" not in stored
        for heading in (
            "Goal Aktif",
            "Selesai/Terverifikasi",
            "Blocker",
            "File Tersentuh",
            "Next Exact Step",
        ):
            assert f"## {heading}" in stored
        assert len(stored.splitlines()) <= 60
        assert len(stored) <= 600 * 4

        # Plain worker summary fallback still overwrites and preserves content.
        fake._responses.append(make_result("WORKER_FREE_MARKER_RINGKASAN"))
        session.process_command("/handoff")
        stored2 = checkpoint.read_text(encoding="utf-8")
        assert "WORKER_FREE_MARKER_RINGKASAN" in stored2
        assert "OLD_CHECKPOINT_CONTENT" not in stored2
    finally:
        session.close()


def test_new_phase_checkpoint_and_new_session(tmp_path: Path) -> None:
    fake = FakeClient([make_result("first done"), make_result("worker new session")])
    session, ws, _ = make_session(tmp_path, fake, session_id="S-old")
    try:
        assert session.process_message("selesai fase satu") == "first done"
        old_id = session.session_id
        fake._responses.clear()
        fake._responses.append(make_result("worker new session"))
        message = session.process_command("/new")
        assert session.session_id != old_id
        assert "Sesi baru:" in message
        assert (ws / "AGENTS_CHECKPOINT.md").is_file()
        assert any(call["role"] == "worker_free" for call in fake.calls)
        rows = session.conn.execute(
            "SELECT session_id FROM sessions ORDER BY rowid"
        ).fetchall()
        assert {r["session_id"] for r in rows} == {old_id, session.session_id}
        snap = session.conn.execute(
            "SELECT handoff_summary FROM epoch_snapshots "
            "WHERE session_id = ? AND lane = 'executor' AND epoch_number = 1",
            (session.session_id,),
        ).fetchone()
        assert snap is not None
        assert "[[JIT_CHECKPOINT]]" in snap["handoff_summary"]
    finally:
        session.close()


def test_explore_subagent_read_only_summary_and_agent_task(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    (ws / "secret.txt").write_text("RAW_EXPLORATION_TOOL_MARKER\n", encoding="utf-8")
    fake = FakeClient(
        [
            make_result(
                tool_calls=[
                    make_tool_call("e-1", "ripgrep", {"pattern": "RAW_EXPLORATION_TOOL_MARKER"})
                ]
            ),
            make_result("Summary: file secret.txt berisi penanda."),
            make_result("main answer"),
        ]
    )
    session, _, _ = make_session(tmp_path, fake, workspace=ws, session_id="S-exp")
    try:
        summary = session.process_command("/explore cari penanda")
        assert "Summary: file secret.txt" in summary
        task_row = session.conn.execute(
            "SELECT * FROM agent_tasks WHERE session_id = ?",
            (session.session_id,),
        ).fetchone()
        assert task_row is not None
        assert task_row["status"] == "completed"
        assert task_row["assigned_agent"] == "explore"
        assert "Summary: file secret.txt" in task_row["output_payload_json"]
        assert "RAW_EXPLORATION_TOOL_MARKER" not in task_row["output_payload_json"]
        sub_calls = [c for c in fake.calls if c.get("role") == "subagent"]
        assert sub_calls and all(c["lane"] == "worker" for c in sub_calls)
        assert [
            s["function"]["name"] for s in sub_calls[0]["tools"]
        ] == ["inspect_receipt", "rehydrate_ref", "read_zoom", "ripgrep"]

        assert session.process_message("lanjut") == "main answer"
        main_call = fake.calls[-1]
        assert main_call["role"] == "executor"
        main_payload = json.dumps(main_call["messages"], ensure_ascii=False)
        assert "Summary: file secret.txt" in main_payload
        assert "RAW_EXPLORATION_TOOL_MARKER" not in main_payload
        assert "tool_calls" not in main_payload or "ripgrep" not in main_payload.split("Summary")[0]
    finally:
        session.close()


def test_learnings_view_requires_explicit_approval_and_approve_command(
    tmp_path: Path,
) -> None:
    fake = FakeClient([make_result("ok")])
    approvals: list[str] = []
    session, ws, _ = make_session(
        tmp_path,
        fake,
        session_id="S-learn",
        confirm_fn=lambda prompt: approvals.append(prompt) or True,
    )
    try:
        session.memory_store.record_hit("Permission denied: file rahasia")
        pending = session.memory_store.pending()
        assert len(pending) == 1
        learning_id = pending[0]["learning_id"]

        denied_session, _, _ = make_session(
            tmp_path / "denied",
            FakeClient([]),
            session_id="S-denied-view",
            confirm_fn=lambda prompt: False,
        )
        try:
            denied = denied_session.process_command("/learnings view")
            assert "Learnings:" in denied
            assert "Permission denied" not in denied
        finally:
            denied_session.close()

        viewed = session.process_command("/learnings view")
        assert "Permission denied: file rahasia" not in viewed  # only hot_md in .md
        assert approvals  # explicit confirmation asked

        approved = session.process_command(f"/learnings approve {learning_id}")
        assert "hot_md" in approved
        hot = (ws / "AGENT_LEARNINGS.md").read_text(encoding="utf-8")
        assert "permission denied" in hot.lower()
        viewed2 = session.process_command("/learnings view")
        assert "permission denied" in viewed2.lower()
        assert any(
            card.source.casefold() == "agent_learnings.md"
            for card in session.jit_store.cards
        )
    finally:
        session.close()


def test_resume_restores_lane_bindings_and_pending_plan_approval(tmp_path: Path) -> None:
    fake1 = FakeClient([make_result("PLAN-01\nTarget files: app.py\nLangkah: x")])
    session1, ws, _ = make_session(tmp_path, fake1, session_id="S-resume-dual")
    try:
        session1.process_command("/planner custom/planner-resume")
        session1.process_command("/plan")
        session1.process_message("susun rencana")
        assert session1._active_plan is not None
    finally:
        session1.close()

    fake2 = FakeClient([make_result("executor resumed")])
    session2, _, _ = make_session(tmp_path, fake2, workspace=ws, session_id="S-resume-dual")
    try:
        info = session2.lane_binding_info()
        assert info["planner"]["model_id"] == "custom/planner-resume"
        assert info["executor"]["model_id"] == "kenari/test-executor"
        assert session2._active_plan is not None
        assert session2._active_plan["plan_id"] == "PLAN-01"
        assert session2._active_plan["status"] == "draft"
        assert session2._plan_awaiting_approval is True
        assert "executor resumed" in session2.process_command("/build")
        assert len(fake2.calls) == 1
        assert fake2.calls[0]["role"] == "executor"
    finally:
        session2.close()

    import pytest

    with pytest.raises(RuntimeError, match="pinned prefix"):
        make_session(
            tmp_path,
            FakeClient([]),
            workspace=ws,
            session_id="S-resume-dual",
            model_override="custom/other",
        )


def test_max_escalations_guard_stops_before_revision(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    (ws / "src").mkdir(parents=True)
    (ws / "src" / "app.py").write_text("def target():\n    return 1\n", encoding="utf-8")
    config = copy.deepcopy(load_config(CONFIG_PATH))
    config["planner_executor"]["max_escalations"] = 1
    failing = [make_tool_call("f-1", "read_file", {"path": "missing.txt"})]
    failing_other = [make_tool_call("f-2", "read_file", {"path": "missing2.txt"})]
    fake = FakeClient(
        [
            make_result("PLAN-01\nTarget files: src/app.py\nLangkah: edit"),
            make_result(tool_calls=failing),
            make_result(tool_calls=failing),
            make_result("PLAN-01 v2\nTarget files: src/app.py\nLangkah revisi"),
            make_result(tool_calls=failing_other),
            make_result(tool_calls=failing_other),
        ]
    )
    session, _, _ = make_session(
        tmp_path, fake, workspace=ws, config=config, session_id="S-maxesc"
    )
    try:
        session.process_command("/plan")
        session.process_message("goal")
        first = session.process_command("/build")
        assert "Eskalasi #1" in first
        second = session.process_command("/build")
        assert second.startswith("Guard:")
        assert "max escalations" in second
        assert len(fake.calls) == 6  # no second planner revision call
        assert fake.calls[-1]["role"] == "executor"
        assert session.last_turn_failed is True
        task = session.conn.execute(
            "SELECT escalation_count FROM tasks WHERE task_id = ?",
            (session.task_id,),
        ).fetchone()
        assert task["escalation_count"] == 1
    finally:
        session.close()


def test_learnings_command_pending_list_and_reject(tmp_path: Path) -> None:
    session, _, _ = make_session(tmp_path, FakeClient([]), session_id="S-learn-list")
    try:
        session.memory_store.record_hit("AssertionError: dup failure")
        second = session.memory_store.record_hit("AssertionError: dup failure")
        listing = session.process_command("/learnings")
        assert "menunggu persetujuan" in listing
        assert second["learning_id"] in listing
        rejected = session.process_command(
            f"/learnings reject {second['learning_id']}"
        )
        assert "rejected" in rejected
        status = session.conn.execute(
            "SELECT tier_status FROM agent_learnings WHERE learning_id = ?",
            (second["learning_id"],),
        ).fetchone()
        assert status["tier_status"] == "rejected"
        assert "tidak ada rule" in session.process_command("/learnings").lower()
    finally:
        session.close()


def test_custom_vault_patterns_loaded_from_config(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    (ws / ".delta_harness").mkdir(parents=True)
    (ws / ".delta_harness" / "vault_patterns.toml").write_text(
        '[[patterns]]\nname = "ticket"\nregex = "TKT-[A-Z]{2}-[0-9]{4}"\n',
        encoding="utf-8",
    )
    session, _, _ = make_session(
        tmp_path, FakeClient([]), workspace=ws, session_id="S-custom"
    )
    try:
        assert session.vault.custom_pattern_count == 1
        scrubbed = session.vault.scrub("ticket TKT-AB-1234", origin_path=ws / "a.txt")
        assert "TKT-AB-1234" not in scrubbed.text
        assert "[SEC_" in scrubbed.text
    finally:
        session.close()


def test_planner_streaming_prints_plan_once_with_approval_hints(tmp_path: Path) -> None:
    plan_marker = "UNIQUE_PLAN_BODY_MARKER_8421"
    streaming_marker = "UNIQUE_STREAMED_PLAN_MARKER_7319"
    plan_body = (
        "PLAN-01\n"
        "Tujuan: ubah target\n"
        "Target files: src/app.py\n"
        "Langkah atomik:\n1. edit target\n"
        "Perintah verifikasi: pytest\n"
        "Risiko: rendah\n"
        + plan_marker
    )
    streamed_text = plan_body + "\n" + streaming_marker

    class StreamingPlannerClient(FakeClient):
        async def chat(self, **kwargs: Any) -> Any:
            self.calls.append(kwargs)
            if not self._responses:
                raise AssertionError("unexpected extra chat call")
            item = self._responses.pop(0)
            callback = kwargs.get("on_delta")
            if callback is not None:
                callback(streamed_text)
            return item

    fake = StreamingPlannerClient([make_result(streamed_text)])
    session, _, stream = make_session(
        tmp_path, fake, session_id="S-plan-stream-once"
    )
    try:
        session.process_command("/plan")
        session.process_message("rencanakan perubahan")
        rendered = stream.getvalue()
        assert rendered.count(plan_marker) == 1
        assert rendered.count(streaming_marker) == 1
        assert rendered.count("Rencana PLAN-01 v1 (draft) menunggu persetujuan.") == 1
        assert "/build" in rendered
        assert "/revise" in rendered
        assert "/cancel" in rendered
        assert session.last_response_streamed is True
    finally:
        session.close()


def test_planner_non_streaming_still_prints_plan_once(tmp_path: Path) -> None:
    plan_marker = "UNIQUE_NONSTREAM_PLAN_MARKER_6153"
    plan_body = (
        "PLAN-01\nTujuan: ubah target\nLangkah: satu\nRisiko: rendah\n"
        + plan_marker
    )
    fake = FakeClient([make_result(plan_body)])
    session, _, stream = make_session(
        tmp_path, fake, session_id="S-plan-nonstream"
    )
    try:
        session.stream = False
        session.process_command("/plan")
        session.process_message("rencanakan perubahan")
        rendered = stream.getvalue()
        assert rendered.count(plan_marker) == 1
        assert rendered.count("Rencana PLAN-01 v1 (draft) menunggu persetujuan.") == 1
        assert "/build" in rendered
        assert "/revise" in rendered
        assert "/cancel" in rendered
        # Plan already rendered explicitly, so CLI callers must not reprint it.
        assert session.last_response_streamed is True
    finally:
        session.close()


def test_escalation_planner_revision_plan_printed_once(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    (ws / "src").mkdir(parents=True)
    (ws / "src" / "app.py").write_text("def target():\n    return 1\n", encoding="utf-8")
    failing = [make_tool_call("f-1", "read_file", {"path": "missing.txt"})]
    revision_marker = "UNIQUE_ESCALATION_REVISION_MARKER_5421"

    class StreamingEscalationClient(FakeClient):
        async def chat(self, **kwargs: Any) -> Any:
            self.calls.append(kwargs)
            if not self._responses:
                raise AssertionError("unexpected extra chat call")
            item = self._responses.pop(0)
            callback = kwargs.get("on_delta")
            content = getattr(item, "content", "") or ""
            if callback is not None and content:
                callback(content)
            return item

    fake = StreamingEscalationClient(
        [
            make_result("PLAN-01\nTarget files: src/app.py\nLangkah: edit"),
            make_result("", tool_calls=failing),
            make_result("", tool_calls=failing),
            make_result(
                "PLAN-01 v2\nTarget files: src/app.py\nLangkah revisi\n"
                + revision_marker
            ),
        ]
    )
    session, _, stream = make_session(
        tmp_path, fake, workspace=ws, session_id="S-esc-stream"
    )
    try:
        session.process_command("/plan")
        session.process_message("kerjakan")
        session.process_command("/build")
        rendered = stream.getvalue()
        assert rendered.count(revision_marker) == 1
        assert rendered.count("Rencana PLAN-01 v2 (draft) menunggu persetujuan.") == 1
        assert rendered.count("/build") >= 1
        assert rendered.count("/revise") >= 1
    finally:
        session.close()
