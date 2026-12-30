"""FR-23 Multi-Agent blackboard, file mutex locks and Supervisor merge tests."""

from __future__ import annotations

import asyncio
import json
import sqlite3
import threading
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from delta_harness.cli import execute_tool_call
from delta_harness.compiler.vault import LocalTokenVault
from delta_harness.config import load_config
from delta_harness.ledger import db
from delta_harness.multi_agent import (
    Blackboard,
    FileMutexLock,
    MultiAgentError,
    MultiAgentOrchestrator,
)
from delta_harness.router import UsageMetrics
from delta_harness.tools.base import ToolError
from delta_harness.tools.path_guard import PathGuard

CONFIG_PATH = Path(__file__).resolve().parent / "fixtures" / "harness.config.json"


class _WorkerClient:
    """Fake async LLM client that writes one file via a tool call, then finishes."""

    def __init__(self, path: str, content: str) -> None:
        self.path = path
        self.content = content
        self.calls: list[dict[str, Any]] = []

    async def chat(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        messages = kwargs.get("messages") or []
        has_tool_result = any(
            isinstance(item, dict) and item.get("role") == "tool"
            for item in messages
        )
        if not has_tool_result:
            return SimpleNamespace(
                content="",
                tool_calls=[
                    {
                        "id": "call-worker-1",
                        "type": "function",
                        "function": {
                            "name": "write_file",
                            "arguments": json.dumps(
                                {"path": self.path, "content": self.content}
                            ),
                        },
                    }
                ],
                usage=UsageMetrics(
                    input_tokens=100,
                    cached_tokens=0,
                    output_tokens=10,
                    usage_status="exact",
                    t_miss=100,
                ),
            )
        return SimpleNamespace(
            content=f"updated {self.path}",
            tool_calls=None,
            usage=UsageMetrics(
                input_tokens=80,
                cached_tokens=20,
                output_tokens=5,
                usage_status="exact",
                t_miss=60,
            ),
        )


def _setup(tmp_path: Path, *, client: Any = None, session_id: str = "S-ma"):
    workspace = tmp_path / "ws"
    workspace.mkdir(exist_ok=True)
    (workspace / "app.py").write_text("VALUE = 1\n", encoding="utf-8")
    (workspace / "other.py").write_text("OTHER = 1\n", encoding="utf-8")
    ledger_path = tmp_path / "ledger.db"
    db.init_ledger_db(ledger_path)
    conn = db.connect(ledger_path)
    db.insert_session(conn, session_id=session_id, pinned_prefix_hash="h", active_mode="multi-agent")
    conn.commit()
    vault = LocalTokenVault(
        include_repo_git_shas=False, include_lockfile_hashes=False
    )
    config = load_config(CONFIG_PATH)
    guard = PathGuard(workspace, config=config)
    orchestrator = MultiAgentOrchestrator(
        conn=conn,
        session_id=session_id,
        workspace=workspace,
        vault=vault,
        config=config,
        client=client,
        path_guard=guard,
        task_id="supervisor-task",
        role="executor",
    )
    return {
        "workspace": workspace,
        "ledger_path": ledger_path,
        "conn": conn,
        "vault": vault,
        "config": config,
        "guard": guard,
        "orchestrator": orchestrator,
        "session_id": session_id,
    }


def test_blackboard_roundtrip_scrubs_secrets_and_persists_in_ledger(
    tmp_path: Path,
) -> None:
    ctx = _setup(tmp_path)
    conn = ctx["conn"]
    try:
        board = Blackboard(conn, session_id="S-ma", vault=ctx["vault"])
        secret = "sk-dummy-blackboard-secret-1234567890"
        first = board.write("handoff:plan", f"use {secret}", written_by_task_id="AT-1")
        assert first["version"] == 1
        assert secret not in first["value"]
        assert "[SEC_" in first["value"]
        second = board.write(
            "handoff:plan", {"next": "other.py"}, expected_version=1
        )
        assert second["version"] == 2
        entry = board.read("handoff:plan")
        assert entry is not None
        assert entry["version"] == 2
        assert "other.py" in entry["value"]
        assert board.read("missing") is None
        with pytest.raises(ValueError):
            board.write("handoff:plan", "stale", expected_version=1)
        # Persisted in ledger and exported for audit.
        resumed = db.resume_session(conn, "S-ma")
        assert resumed is not None
        assert any(
            row["key"] == "handoff:plan" for row in resumed.blackboard_entries
        )
        exported = db.export_audit(conn, session_id="S-ma")
        assert exported["blackboard"]
        assert exported["blackboard"][0]["key"] == "handoff:plan"
    finally:
        conn.close()


def test_file_mutex_lock_blocks_two_workers_on_same_file(tmp_path: Path) -> None:
    ctx = _setup(tmp_path)
    conn = ctx["conn"]
    try:
        locks = FileMutexLock(conn, session_id="S-ma", vault=ctx["vault"])
        target = (ctx["workspace"] / "app.py").resolve()
        path_text = str(target)
        db.insert_agent_task(
            conn,
            task_id="AT-A",
            session_id="S-ma",
            assigned_agent="worker",
            mode="multi-agent",
            input_spec_json=ctx["vault"].scrub("{}"),
            status="running",
        )
        db.insert_agent_task(
            conn,
            task_id="AT-B",
            session_id="S-ma",
            assigned_agent="worker",
            mode="multi-agent",
            input_spec_json=ctx["vault"].scrub("{}"),
            status="running",
        )
        conn.commit()
        acquired = locks.acquire(
            path_text, task_id="AT-A", base_sha256="abc123"
        )
        assert acquired["locked_by_task_id"] == "AT-A"
        assert acquired["base_sha256"] == "abc123"
        with pytest.raises(MultiAgentError) as excinfo:
            locks.acquire(path_text, task_id="AT-B", base_sha256="abc123")
        assert excinfo.value.code == "file_locked"
        assert locks.release(path_text, task_id="AT-A") is True
        second = locks.acquire(path_text, task_id="AT-B", base_sha256="abc123")
        assert second["locked_by_task_id"] == "AT-B"
        assert len(locks.list()) == 1
    finally:
        conn.close()


def test_file_mutex_lock_is_atomic_across_connections(tmp_path: Path) -> None:
    ctx = _setup(tmp_path)
    ledger_path = ctx["ledger_path"]
    conn = ctx["conn"]
    try:
        for task_id in ("AT-T1", "AT-T2"):
            db.insert_agent_task(
                conn,
                task_id=task_id,
                session_id="S-ma",
                assigned_agent="worker",
                mode="multi-agent",
                input_spec_json=ctx["vault"].scrub("{}"),
                status="running",
            )
        conn.commit()
    finally:
        conn.close()
    target = str((ctx["workspace"] / "app.py").resolve())
    results: list[str] = []
    barrier = threading.Barrier(2)

    def worker(task_id: str) -> None:
        local = db.connect(ledger_path)
        try:
            locks = FileMutexLock(
                local,
                session_id="S-ma",
                vault=LocalTokenVault(
                    include_repo_git_shas=False, include_lockfile_hashes=False
                ),
            )
            barrier.wait(timeout=5)
            try:
                locks.acquire(target, task_id=task_id, base_sha256="base")
                results.append(f"ok:{task_id}")
            except MultiAgentError:
                results.append(f"conflict:{task_id}")
        finally:
            local.close()

    threads = [
        threading.Thread(target=worker, args=("AT-T1",)),
        threading.Thread(target=worker, args=("AT-T2",)),
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=10)
    assert len(results) == 2
    assert sum(item.startswith("ok:") for item in results) == 1
    assert sum(item.startswith("conflict:") for item in results) == 1


def test_worker_artifacts_merge_only_by_supervisor_and_detect_conflict(
    tmp_path: Path,
) -> None:
    client = _WorkerClient("app.py", "VALUE = 2\n")
    ctx = _setup(tmp_path, client=client)
    orchestrator: MultiAgentOrchestrator = ctx["orchestrator"]
    workspace: Path = ctx["workspace"]

    async def scenario() -> dict[str, Any]:
        record = await orchestrator.spawn_subagent(
            "update app.py", agent="writer", context={"hint": "simple"}
        )
        task_id = record["task_id"]
        await orchestrator.wait(task_id)
        # Worker writes are isolated: main workspace is unchanged until merge.
        assert (workspace / "app.py").read_text(encoding="utf-8") == "VALUE = 1\n"
        assert orchestrator._tasks[task_id]["status"] == "completed"
        # Worker lanes cannot merge (Supervisor-only policy).
        worker_orchestrator = MultiAgentOrchestrator(
            conn=ctx["conn"],
            session_id=ctx["session_id"],
            workspace=workspace,
            vault=ctx["vault"],
            config=ctx["config"],
            path_guard=ctx["guard"],
            role="worker",
        )
        with pytest.raises(MultiAgentError) as excinfo:
            worker_orchestrator.merge(task_id)
        assert excinfo.value.code == "supervisor_only"
        merged = orchestrator.merge(task_id)
        assert merged["status"] == "merged"
        assert "app.py" in merged["merged_files"]
        assert (workspace / "app.py").read_text(encoding="utf-8") == "VALUE = 2\n"
        # Locks are released after merge.
        assert orchestrator.locks.list() == []
        row = ctx["conn"].execute(
            "SELECT status, output_payload_json FROM agent_tasks WHERE task_id = ?",
            (task_id,),
        ).fetchone()
        assert row["status"] == "completed"
        assert "merged" in str(row["output_payload_json"])

        # A second worker based on the stale baseline conflicts at merge time.
        stale_client = _WorkerClient("app.py", "VALUE = 3\n")
        orchestrator.client = stale_client
        record2 = await orchestrator.spawn_subagent("stale app.py update")
        second_id = record2["task_id"]
        await orchestrator.wait(second_id)
        workspace_app = workspace / "app.py"
        workspace_app.write_text("VALUE = 99\n", encoding="utf-8")
        with pytest.raises(MultiAgentError) as conflict:
            orchestrator.merge(second_id)
        assert conflict.value.code == "merge_conflict"
        assert workspace_app.read_text(encoding="utf-8") == "VALUE = 99\n"
        status_row = ctx["conn"].execute(
            "SELECT status FROM agent_tasks WHERE task_id = ?", (second_id,)
        ).fetchone()
        assert status_row["status"] == "conflict"
        return {"first": task_id, "second": second_id}

    try:
        asyncio.run(scenario())
    finally:
        ctx["conn"].close()


def test_two_workers_writing_same_file_one_is_blocked_by_mutex(
    tmp_path: Path,
) -> None:
    class _ContendedClient:
        def __init__(self) -> None:
            self.tool_results: list[str] = []
            self.arrived = 0
            self.both_here = asyncio.Event()

        async def chat(self, **kwargs: Any) -> Any:
            task_id = str(kwargs.get("task_id") or "")
            messages = kwargs.get("messages") or []
            tool_messages = [
                item
                for item in messages
                if isinstance(item, dict) and item.get("role") == "tool"
            ]
            if not tool_messages:
                content = f"VALUE = '{task_id[-2:]}'\n"
                return SimpleNamespace(
                    content="",
                    tool_calls=[
                        {
                            "id": f"call-{task_id}",
                            "type": "function",
                            "function": {
                                "name": "write_file",
                                "arguments": json.dumps(
                                    {"path": "app.py", "content": content}
                                ),
                            },
                        }
                    ],
                    usage=UsageMetrics(
                        input_tokens=20,
                        cached_tokens=0,
                        output_tokens=5,
                        usage_status="exact",
                        t_miss=20,
                    ),
                )
            self.tool_results.append(str(tool_messages[-1].get("content") or ""))
            self.arrived += 1
            if self.arrived >= 2:
                self.both_here.set()
            await asyncio.wait_for(self.both_here.wait(), timeout=5)
            return SimpleNamespace(
                content="done",
                tool_calls=None,
                usage=UsageMetrics(
                    input_tokens=10,
                    cached_tokens=0,
                    output_tokens=2,
                    usage_status="exact",
                    t_miss=10,
                ),
            )

    client = _ContendedClient()
    ctx = _setup(tmp_path, client=client)
    orchestrator: MultiAgentOrchestrator = ctx["orchestrator"]
    workspace: Path = ctx["workspace"]

    async def scenario() -> None:
        first, second = await asyncio.gather(
            orchestrator.spawn_subagent("write app.py A"),
            orchestrator.spawn_subagent("write app.py B"),
        )
        await orchestrator.wait(first["task_id"])
        await orchestrator.wait(second["task_id"])
        assert len(client.tool_results) == 2
        assert sum("file_locked" in item for item in client.tool_results) == 1
        assert orchestrator.locks.list() == []
        # Only the lock winner has an artifact; main workspace still unchanged.
        artifacts = (
            orchestrator._tasks[first["task_id"]]["artifacts"],
            orchestrator._tasks[second["task_id"]]["artifacts"],
        )
        assert sum(bool(item) for item in artifacts) == 1
        assert (workspace / "app.py").read_text(encoding="utf-8") == "VALUE = 1\n"

    try:
        asyncio.run(scenario())
    finally:
        ctx["conn"].close()


def test_two_workers_write_different_files_and_merge_without_conflict(
    tmp_path: Path,
) -> None:
    class _MultiFileClient:
        def __init__(self) -> None:
            self.paths: list[str] = []

        async def chat(self, **kwargs: Any) -> Any:
            messages = kwargs.get("messages") or []
            user = next(
                (
                    str(item.get("content") or "")
                    for item in messages
                    if isinstance(item, dict) and item.get("role") == "user"
                ),
                "",
            )
            has_tool_result = any(
                isinstance(item, dict) and item.get("role") == "tool"
                for item in messages
            )
            if "app.py" in user and not has_tool_result:
                return SimpleNamespace(
                    content="",
                    tool_calls=[
                        {
                            "id": "call-a",
                            "type": "function",
                            "function": {
                                "name": "write_file",
                                "arguments": json.dumps(
                                    {"path": "app.py", "content": "VALUE = 7\n"}
                                ),
                            },
                        }
                    ],
                    usage=UsageMetrics(input_tokens=50, cached_tokens=10, output_tokens=5, usage_status="exact", t_miss=40),
                )
            if "other.py" in user and not has_tool_result:
                return SimpleNamespace(
                    content="",
                    tool_calls=[
                        {
                            "id": "call-b",
                            "type": "function",
                            "function": {
                                "name": "write_file",
                                "arguments": json.dumps(
                                    {"path": "other.py", "content": "OTHER = 9\n"}
                                ),
                            },
                        }
                    ],
                    usage=UsageMetrics(input_tokens=50, cached_tokens=10, output_tokens=5, usage_status="exact", t_miss=40),
                )
            return SimpleNamespace(
                content="done",
                tool_calls=None,
                usage=UsageMetrics(input_tokens=40, cached_tokens=10, output_tokens=3, usage_status="exact", t_miss=30),
            )

    ctx = _setup(tmp_path, client=_MultiFileClient())
    orchestrator: MultiAgentOrchestrator = ctx["orchestrator"]
    workspace: Path = ctx["workspace"]

    async def scenario() -> None:
        first, second = await asyncio.gather(
            orchestrator.spawn_subagent("update app.py"),
            orchestrator.spawn_subagent("update other.py"),
        )
        await orchestrator.wait(first["task_id"])
        await orchestrator.wait(second["task_id"])
        merged_1 = orchestrator.merge(first["task_id"])
        merged_2 = orchestrator.merge(second["task_id"])
        assert "app.py" in merged_1["merged_files"]
        assert "other.py" in merged_2["merged_files"]
        assert (workspace / "app.py").read_text(encoding="utf-8") == "VALUE = 7\n"
        assert (workspace / "other.py").read_text(encoding="utf-8") == "OTHER = 9\n"

    try:
        asyncio.run(scenario())
    finally:
        ctx["conn"].close()


def test_session_multi_agent_spawns_worker_and_merges_artifact_across_turns(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from delta_harness.cli import HarnessSession
    from delta_harness.config import load_config
    from delta_harness.router import UsageMetrics

    monkeypatch.setenv("DELTA_HARNESS_HOME", str(tmp_path / "home"))
    ws = tmp_path / "ws"
    ws.mkdir()
    (ws / "app.py").write_text("VALUE = 1\n", encoding="utf-8")
    config_path = Path(__file__).resolve().parent / "fixtures" / "harness.config.json"
    cfg = load_config(config_path)

    class _SupervisorWorkerClient:
        def __init__(self) -> None:
            self.supervisor_calls = 0
            self.worker_calls = 0

        async def chat(self, **kwargs: Any) -> Any:
            messages = kwargs.get("messages") or []
            if kwargs.get("role") == "subagent":
                self.worker_calls += 1
                has_tool = any(
                    isinstance(item, dict) and item.get("role") == "tool"
                    for item in messages
                )
                if not has_tool:
                    return SimpleNamespace(
                        content="",
                        tool_calls=[
                            {
                                "id": "call-w-1",
                                "type": "function",
                                "function": {
                                    "name": "write_file",
                                    "arguments": json.dumps(
                                        {"path": "app.py", "content": "VALUE = 42\n"}
                                    ),
                                },
                            }
                        ],
                        usage=UsageMetrics(
                            input_tokens=50,
                            cached_tokens=0,
                            output_tokens=10,
                            usage_status="exact",
                            t_miss=50,
                        ),
                    )
                return SimpleNamespace(
                    content="worker updated app.py",
                    tool_calls=None,
                    usage=UsageMetrics(
                        input_tokens=30,
                        cached_tokens=0,
                        output_tokens=5,
                        usage_status="exact",
                        t_miss=30,
                    ),
                )
            self.supervisor_calls += 1
            tool_messages = [
                item
                for item in messages
                if isinstance(item, dict) and item.get("role") == "tool"
            ]
            if len(tool_messages) == 0:
                return SimpleNamespace(
                    content="",
                    tool_calls=[
                        {
                            "id": "call-s-1",
                            "type": "function",
                            "function": {
                                "name": "spawn_subagent",
                                "arguments": json.dumps(
                                    {"task": "update app.py to 42", "agent": "writer"}
                                ),
                            },
                        }
                    ],
                    usage=UsageMetrics(
                        input_tokens=100,
                        cached_tokens=0,
                        output_tokens=10,
                        usage_status="exact",
                        t_miss=100,
                    ),
                )
            if len(tool_messages) == 1:
                spawned = json.loads(str(tool_messages[0].get("content") or "{}"))
                task_id = spawned.get("task_id")
                assert task_id
                return SimpleNamespace(
                    content="",
                    tool_calls=[
                        {
                            "id": "call-s-2",
                            "type": "function",
                            "function": {
                                "name": "merge_artifacts",
                                "arguments": json.dumps({"task_id": task_id}),
                            },
                        }
                    ],
                    usage=UsageMetrics(
                        input_tokens=100,
                        cached_tokens=0,
                        output_tokens=10,
                        usage_status="exact",
                        t_miss=100,
                    ),
                )
            return SimpleNamespace(
                content="merged successfully",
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

    client = _SupervisorWorkerClient()
    session = HarnessSession(
        config=cfg,
        config_path=config_path,
        workspace=ws,
        interactive=False,
        client=client,
        ledger_path=tmp_path / "ledger.db",
        usage_db_path=tmp_path / "usage.db",
        session_id="S-ma-session",
        mode="multi-agent",
    )
    try:
        response = session.process_message("delegate and merge")
        assert response == "merged successfully"
        assert client.supervisor_calls == 3
        assert client.worker_calls == 2
        assert (ws / "app.py").read_text(encoding="utf-8") == "VALUE = 42\n"
        # Worker task and merged artifact are persisted in the ledger.
        row = session.conn.execute(
            "SELECT status, output_payload_json FROM agent_tasks WHERE session_id = ?",
            ("S-ma-session",),
        ).fetchone()
        assert row is not None
        assert row["status"] == "completed"
        assert "merged" in str(row["output_payload_json"])
    finally:
        session.close()


def test_gate_v06_parallel_workers_no_conflict_and_per_task_token_cost(
    tmp_path: Path,
) -> None:
    """Gate v0.6 evidence: parallel writes avoid conflicts + cost per task."""

    class _ParallelClient:
        def __init__(self, usage_db_path: Path) -> None:
            self.usage_db_path = usage_db_path
            self.lock = threading.Lock()

        async def chat(self, **kwargs: Any) -> Any:
            messages = kwargs.get("messages") or []
            task_id = str(kwargs.get("task_id") or "")
            has_tool = any(
                isinstance(item, dict) and item.get("role") == "tool"
                for item in messages
            )
            if not has_tool:
                user_text = " ".join(
                    str(item.get("content") or "")
                    for item in messages
                    if isinstance(item, dict)
                )
                if "other.py" in user_text:
                    path = "other.py"
                    content = "OTHER = 3\n"
                else:
                    path = "app.py"
                    content = "VALUE = 3\n"
                return SimpleNamespace(
                    content="",
                    tool_calls=[
                        {
                            "id": f"call-{task_id}",
                            "type": "function",
                            "function": {
                                "name": "write_file",
                                "arguments": json.dumps({"path": path, "content": content}),
                            },
                        }
                    ],
                    usage=UsageMetrics(
                        input_tokens=120,
                        cached_tokens=20,
                        output_tokens=15,
                        usage_status="exact",
                        t_miss=100,
                    ),
                )
            return SimpleNamespace(
                content="done",
                tool_calls=None,
                usage=UsageMetrics(
                    input_tokens=60,
                    cached_tokens=10,
                    output_tokens=5,
                    usage_status="exact",
                    t_miss=50,
                ),
            )

    client = _ParallelClient(tmp_path / "usage.db")
    ctx = _setup(tmp_path, client=client)
    orchestrator: MultiAgentOrchestrator = ctx["orchestrator"]
    workspace: Path = ctx["workspace"]

    async def scenario() -> None:
        first, second = await asyncio.gather(
            orchestrator.spawn_subagent("update app.py"),
            orchestrator.spawn_subagent("update other.py"),
        )
        await orchestrator.wait(first["task_id"])
        await orchestrator.wait(second["task_id"])
        assert orchestrator.merge(first["task_id"])["merged_files"] == ["app.py"]
        assert orchestrator.merge(second["task_id"])["merged_files"] == ["other.py"]
        assert (workspace / "app.py").read_text(encoding="utf-8") == "VALUE = 3\n"
        assert (workspace / "other.py").read_text(encoding="utf-8") == "OTHER = 3\n"
        assert orchestrator.locks.list() == []

    try:
        asyncio.run(scenario())
    finally:
        ctx["conn"].close()

    # Per-task token cost is reported (input+cached+output accounting captured
    # in worker_tokens and persisted to global usage telemetry).
    conn = sqlite3.connect(tmp_path / "usage.db")
    try:
        rows = conn.execute(
            "SELECT request_id, agent_tier, input_tokens, task_id "
            "FROM llm_usage_events ORDER BY request_id"
        ).fetchall()
    finally:
        conn.close()
    assert len(rows) == 2
    assert {row[1] for row in rows} == {"subagent"}
    assert {row[0].split("-", 1)[1] for row in rows} == {row[3] for row in rows}
    for row in rows:
        assert row[2] == 120 + 15 + 60 + 5
    # Compare with a single-agent baseline token count for the same task.
    single_agent_tokens = 150
    total_worker_tokens = sum(int(row[2]) for row in rows)
    per_task_cost = {
        str(row[3]): int(row[2]) for row in rows
    }
    assert sum(per_task_cost.values()) == total_worker_tokens == 400
    assert set(per_task_cost.values()) == {200}
    assert total_worker_tokens > single_agent_tokens  # both workers reported


def test_execute_tool_call_multi_agent_blackboard_spawn_merge_and_guards(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("DELTA_HARNESS_HOME", str(tmp_path / "home"))
    client = _WorkerClient("app.py", "VALUE = 5\n")
    ctx = _setup(tmp_path, client=client)
    conn = ctx["conn"]
    try:
        common = dict(
            path_guard=ctx["guard"],
            vault=ctx["vault"],
            conn=conn,
            session_id=ctx["session_id"],
            config=ctx["config"],
            workspace=ctx["workspace"],
            confirm_fn=lambda prompt: True,
            mode="multi-agent",
            lane="executor",
        )
        written = json.loads(
            execute_tool_call(
                "blackboard_write",
                {"key": "task:contract", "value": {"step": 1}},
                **common,
            )
        )
        assert written["version"] == 1
        read = json.loads(
            execute_tool_call(
                "blackboard_read", {"key": "task:contract"}, **common
            )
        )
        assert read["found"] is True
        assert "step" in read["value"]
        # Spawn worker synchronously with injected client; worker writes staging.
        spawned = json.loads(
            execute_tool_call(
                "spawn_subagent",
                {"task": "update app.py", "agent": "writer"},
                **common,
                client=client,
                task_id="supervisor",
            )
        )
        task_id = spawned["task_id"]
        assert spawned["status"] == "completed"
        assert "app.py" in spawned["artifacts"]
        assert (ctx["workspace"] / "app.py").read_text(encoding="utf-8") == "VALUE = 1\n"
        merged = json.loads(
            execute_tool_call(
                "merge_artifacts", {"task_id": task_id}, **common
            )
        )
        assert merged["status"] == "merged"
        assert "app.py" in merged["merged_files"]
        assert (ctx["workspace"] / "app.py").read_text(encoding="utf-8") == "VALUE = 5\n"

        # Coding-only tool is forbidden in multi-agent mode.
        with pytest.raises(ToolError) as forbidden:
            execute_tool_call("read_file", {"path": "app.py"}, **common)
        assert forbidden.value.code == "mode_forbidden"
        # Worker lane cannot merge artifacts (Supervisor-only).
        with pytest.raises(ToolError) as policy:
            execute_tool_call(
                "merge_artifacts",
                {"task_id": task_id},
                **{**common, "lane": "worker"},
            )
        assert policy.value.code == "supervisor_only"
        # Planner lane is also not a Supervisor.
        with pytest.raises(ToolError) as planner_policy:
            execute_tool_call(
                "merge_artifacts",
                {"task_id": task_id},
                **{**common, "lane": "planner"},
            )
        assert planner_policy.value.code == "supervisor_only"
        # Multi-agent tool is forbidden in coding mode.
        with pytest.raises(ToolError) as coding_forbidden:
            execute_tool_call(
                "blackboard_read",
                {"key": "task:contract"},
                **{**common, "mode": "coding"},
            )
        assert coding_forbidden.value.code == "mode_forbidden"
    finally:
        conn.close()
