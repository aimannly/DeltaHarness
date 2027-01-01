"""Multi-agent blackboard, SHA-256 file mutex locks and Supervisor/worker tools (FR-23).

The implementation follows the PRD v0.6 contract:

* Shared state lives in SQLite (``blackboard_entries`` and
  ``file_mutex_locks`` in the per-project ledger).  Lock acquisition runs
  inside ``BEGIN IMMEDIATE`` (see :func:`delta_harness.ledger.db.acquire_file_lock`)
  so two workers cannot write the same file concurrently.
* Worker subagents run in an isolated temporary workspace copy, outside the
  workspace's ``.delta_harness`` state directory (which is never-write for
  tools).  They never touch the main workspace directly; their changed files
  are recorded as artifacts under ``<workspace>/.delta_harness/agents/<task_id>``
  and merged back only by the Supervisor via ``merge_artifacts``.
* All free text stored in SQLite is scrubbed through :class:`LocalTokenVault`
  and wrapped in :class:`ScrubbedText` before insert.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
import shutil
import sqlite3
import stat
import tempfile
import uuid
from collections.abc import Callable, Mapping
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import Any

from delta_harness.compiler.jit_rules import (
    sanitize_untrusted_text,
    wrap_untrusted_tool_result,
)
from delta_harness.compiler.vault import LocalTokenVault, ScrubbedText
from delta_harness.ledger import db
from delta_harness.tools.base import ToolError
from delta_harness.tools.path_guard import PathGuard, open_verified

__all__ = [
    "Blackboard",
    "FileMutexLock",
    "MultiAgentError",
    "MultiAgentOrchestrator",
    "blackboard_read",
    "blackboard_write",
    "merge_artifacts",
    "spawn_subagent",
]

_DEFAULT_LOCK_TTL_SECONDS = 300
_MAX_SUBAGENT_TURNS = 8
_SNAPSHOT_SKIP_DIRS = frozenset(
    {
        ".git",
        ".delta_harness",
        ".venv",
        "__pycache__",
        ".pytest_cache",
        "node_modules",
    }
)


class MultiAgentError(ToolError):
    """Structured multi-agent failure (conflict, policy, missing artifact)."""

    code = "multi_agent_error"


def _hash_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _hash_text(text: str) -> str:
    return _hash_bytes(text.encode("utf-8"))


class Blackboard:
    """Scrubbed key/value blackboard stored in the per-project ledger."""

    def __init__(
        self,
        conn: sqlite3.Connection,
        *,
        session_id: str,
        vault: LocalTokenVault,
    ) -> None:
        self.conn = conn
        self.session_id = session_id
        self.vault = vault

    def read(self, key: str) -> dict[str, Any] | None:
        entry = db.read_blackboard_entry(
            self.conn, session_id=self.session_id, key=key
        )
        if entry is None:
            return None
        value = str(entry.get("value_scrubbed") or "")
        return {
            "key": str(entry.get("key")),
            "value": value,
            "version": int(entry.get("version") or 1),
            "written_by_task_id": entry.get("written_by_task_id"),
            "updated_at": entry.get("updated_at"),
        }

    def write(
        self,
        key: str,
        value: Any,
        *,
        written_by_task_id: str | None = None,
        expected_version: int | None = None,
    ) -> dict[str, Any]:
        if isinstance(value, str):
            payload = value
        else:
            payload = json.dumps(value, ensure_ascii=False, sort_keys=True)
        scrubbed = self.vault.scrub(payload)
        task_ref = (
            self.vault.scrub(str(written_by_task_id)).text
            if written_by_task_id is not None
            else None
        )
        version = db.upsert_blackboard_entry(
            self.conn,
            session_id=self.session_id,
            key=key,
            value_scrubbed=scrubbed,
            written_by_task_id=task_ref,
            expected_version=expected_version,
        )
        entry = db.read_blackboard_entry(
            self.conn, session_id=self.session_id, key=key
        )
        return {
            "key": str(entry.get("key") if entry else key),
            "value": str(entry.get("value_scrubbed") if entry else scrubbed.text),
            "version": int(version),
            "written_by_task_id": task_ref,
            "updated_at": str(entry.get("updated_at") if entry else ""),
        }

    def list_entries(self) -> list[dict[str, Any]]:
        entries = db.list_blackboard_entries(
            self.conn, session_id=self.session_id
        )
        return [
            {
                "key": str(item.get("key")),
                "value": str(item.get("value_scrubbed") or ""),
                "version": int(item.get("version") or 1),
                "written_by_task_id": item.get("written_by_task_id"),
                "updated_at": item.get("updated_at"),
            }
            for item in entries
        ]


class FileMutexLock:
    """SHA-256-keyed file mutex lock backed by ``file_mutex_locks``."""

    def __init__(
        self,
        conn: sqlite3.Connection,
        *,
        session_id: str,
        vault: LocalTokenVault,
        ttl_seconds: int = _DEFAULT_LOCK_TTL_SECONDS,
        now_fn: Callable[[], datetime] | None = None,
    ) -> None:
        self.conn = conn
        self.session_id = session_id
        self.vault = vault
        self.ttl_seconds = max(1, int(ttl_seconds))
        self._now_fn = now_fn or (lambda: datetime.now(timezone.utc))

    def acquire(
        self,
        canonical_path: str,
        *,
        task_id: str,
        base_sha256: str,
        now: datetime | None = None,
    ) -> dict[str, Any]:
        path_text = str(canonical_path or "").strip()
        if not path_text:
            raise MultiAgentError(
                "canonical_path must not be empty", code="invalid_arguments"
            )
        scrubbed_path = self.vault.scrub(path_text)
        try:
            return db.acquire_file_lock(
                self.conn,
                session_id=self.session_id,
                canonical_path=scrubbed_path,
                locked_by_task_id=task_id,
                base_sha256=str(base_sha256 or ""),
                ttl_seconds=self.ttl_seconds,
                now=now or self._now_fn(),
            )
        except db.FileLockConflict as exc:
            raise MultiAgentError(str(exc), code="file_locked") from exc

    def release(
        self, canonical_path: str, *, task_id: str
    ) -> bool:
        scrubbed_path = self.vault.scrub(str(canonical_path or "").strip())
        return db.release_file_lock(
            self.conn,
            session_id=self.session_id,
            canonical_path=scrubbed_path,
            locked_by_task_id=task_id,
        )

    def release_all(self, *, task_id: str) -> int:
        return db.release_locks_for_task(
            self.conn, session_id=self.session_id, locked_by_task_id=task_id
        )

    def list(self) -> list[dict[str, Any]]:
        return db.list_file_locks(self.conn, session_id=self.session_id)

    def cleanup_expired(self, *, now: datetime | None = None) -> int:
        return db.cleanup_expired_file_locks(
            self.conn, now=now or self._now_fn()
        )


def blackboard_read(
    key: str,
    *,
    conn: sqlite3.Connection,
    session_id: str,
    vault: LocalTokenVault,
    config: Mapping[str, Any] | None = None,
    workspace: Any = None,
    lane: str = "executor",
    epoch_number: int = 1,
    **_: Any,
) -> str:
    """Read a shared key; returns JSON with ``found``/``value``/``version``."""
    del config, workspace, lane, epoch_number
    if not isinstance(key, str) or not key.strip():
        raise ToolError("key must be a non-empty string", code="invalid_arguments")
    board = Blackboard(conn, session_id=session_id, vault=vault)
    entry = board.read(key.strip())
    if entry is None:
        return json.dumps(
            {"key": key.strip(), "found": False, "value": None, "version": 0},
            ensure_ascii=False,
            sort_keys=True,
        )
    return json.dumps(
        {
            "key": entry["key"],
            "found": True,
            "value": entry["value"],
            "version": entry["version"],
            "written_by_task_id": entry["written_by_task_id"],
        },
        ensure_ascii=False,
        sort_keys=True,
    )


def blackboard_write(
    key: str,
    value: Any,
    *,
    conn: sqlite3.Connection,
    session_id: str,
    vault: LocalTokenVault,
    written_by_task_id: str | None = None,
    expected_version: int | None = None,
    config: Mapping[str, Any] | None = None,
    workspace: Any = None,
    lane: str = "executor",
    epoch_number: int = 1,
    **_: Any,
) -> str:
    """Write a shared key (scrubbed) and return JSON metadata."""
    del config, workspace, lane, epoch_number
    if not isinstance(key, str) or not key.strip():
        raise ToolError("key must be a non-empty string", code="invalid_arguments")
    if expected_version is not None:
        if isinstance(expected_version, bool) or not isinstance(
            expected_version, int
        ):
            raise ToolError(
                "expected_version must be an integer", code="invalid_arguments"
            )
    board = Blackboard(conn, session_id=session_id, vault=vault)
    try:
        entry = board.write(
            key.strip(),
            value,
            written_by_task_id=written_by_task_id,
            expected_version=expected_version,
        )
    except ValueError as exc:
        raise ToolError(str(exc), code="blackboard_conflict") from exc
    return json.dumps(entry, ensure_ascii=False, sort_keys=True)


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


def _is_hardlinked_file(path: Path) -> bool:
    try:
        info = os.lstat(path)
    except OSError:
        return False
    return stat.S_ISREG(info.st_mode) and int(
        getattr(info, "st_nlink", 1) or 1
    ) > 1


def _has_link_component(path: Path, anchor: Path | None = None) -> bool:
    """Return True when *path* or an ancestor up to *anchor* is a link."""
    current = Path(os.path.abspath(path))
    stop = Path(os.path.abspath(anchor)) if anchor is not None else None
    while True:
        if _is_link_like(current):
            return True
        if stop is not None and current == stop:
            return False
        if current.parent == current:
            return False
        current = current.parent


def _lexically_within(path: Path, root: Path) -> bool:
    try:
        candidate = os.path.normcase(os.path.abspath(path))
        base = os.path.normcase(os.path.abspath(root))
        return os.path.commonpath((candidate, base)) == base
    except (OSError, ValueError):
        return False


def _safe_canonical_root(path: Path, *, anchor: Path) -> Path:
    if _has_link_component(path, anchor):
        raise MultiAgentError(
            f"refusing to use link/junction root: {path.name}",
            code="path_denied",
        )
    canonical = Path(os.path.realpath(os.path.abspath(path)))
    anchor_canonical = Path(os.path.realpath(os.path.abspath(anchor)))
    if not _lexically_within(canonical, anchor_canonical):
        raise MultiAgentError(
            f"root escapes containment: {path.name}",
            code="path_denied",
        )
    return canonical


def _safe_remove_tree(path: Path) -> None:
    """Remove a tree without ever following symlinks/junctions."""
    if not os.path.lexists(path):
        return
    if _is_link_like(path):
        try:
            if path.is_symlink():
                os.unlink(path)
            else:
                os.rmdir(path)
        except OSError:
            pass
        return
    if path.is_dir():
        try:
            entries = list(os.scandir(path))
        except OSError:
            return
        for entry in entries:
            _safe_remove_tree(Path(entry.path))
        try:
            os.rmdir(path)
        except OSError:
            pass
        return
    try:
        path.unlink()
    except OSError:
        pass


def _snapshot_workspace(root: Path) -> dict[str, str]:
    """Return relative POSIX path -> SHA-256 for all regular files under root."""
    snapshot: dict[str, str] = {}
    for dirpath, dirnames, filenames in os.walk(root, followlinks=False):
        base = Path(dirpath)
        dirnames[:] = sorted(
            name
            for name in dirnames
            if name.lower() not in _SNAPSHOT_SKIP_DIRS
            and not _is_link_like(base / name)
        )
        for filename in sorted(filenames):
            full = base / filename
            try:
                if (
                    _is_link_like(full)
                    or _is_hardlinked_file(full)
                    or not full.is_file()
                ):
                    continue
                relative = full.relative_to(root).as_posix()
                snapshot[relative] = _hash_bytes(full.read_bytes())
            except OSError:
                continue
    return snapshot


def _copy_workspace(src: Path, destination: Path) -> None:
    destination.mkdir(parents=True, exist_ok=True)
    for item in sorted(src.iterdir(), key=lambda p: p.name):
        if item.name.lower() in _SNAPSHOT_SKIP_DIRS:
            continue
        if _is_link_like(item):
            continue
        target = destination / item.name
        if item.is_dir():
            _copy_workspace(item, target)
        elif item.is_file():
            if _is_hardlinked_file(item):
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(item, target)


def _collect_changes(
    base_snapshot: Mapping[str, str], worker_root: Path
) -> dict[str, dict[str, Any]]:
    """Compare worker workspace to its baseline; return changed files."""
    current = _snapshot_workspace(worker_root)
    changes: dict[str, dict[str, Any]] = {}
    for relative, sha in current.items():
        if base_snapshot.get(relative) != sha:
            changes[relative] = {
                "change": "added" if relative not in base_snapshot else "modified",
                "base_sha256": base_snapshot.get(relative),
                "sha256": sha,
                "path": (worker_root / relative),
            }
    for relative, sha in base_snapshot.items():
        if relative not in current:
            changes[relative] = {
                "change": "deleted",
                "base_sha256": sha,
                "sha256": None,
                "path": None,
            }
    return changes


class MultiAgentOrchestrator:
    """Supervisor-side runtime for spawn/blackboard/merge (FR-23)."""

    def __init__(
        self,
        *,
        conn: sqlite3.Connection,
        session_id: str,
        workspace: Path,
        vault: LocalTokenVault,
        config: Mapping[str, Any] | None = None,
        client: Any = None,
        path_guard: Any = None,
        task_id: str | None = None,
        parent_task_id: str | None = None,
        role: str = "executor",
    ) -> None:
        self.conn = conn
        self.session_id = session_id
        self.workspace = Path(workspace).resolve()
        self.vault = vault
        self.config = config or {}
        self.client = client
        if path_guard is None:
            raise MultiAgentError(
                "path_guard is required for multi-agent mode",
                code="path_guard_required",
            )
        self.path_guard = path_guard
        self.task_id = task_id
        self.parent_task_id = parent_task_id
        self.role = str(role or "executor")
        self.blackboard = Blackboard(conn, session_id=session_id, vault=vault)
        self.locks = FileMutexLock(conn, session_id=session_id, vault=vault)
        self.agents_root = self.workspace / ".delta_harness" / "agents"
        self._max_concurrent = 3
        runtime = self.config.get("runtime") if isinstance(self.config, Mapping) else None
        if isinstance(runtime, Mapping):
            try:
                self._max_concurrent = max(
                    1, int(runtime.get("max_concurrent_subagents", 3))
                )
            except (TypeError, ValueError):
                self._max_concurrent = 3
        self._tasks: dict[str, dict[str, Any]] = {}
        self._workers: dict[str, asyncio.Task[Any]] = {}

    # --- Helpers -----------------------------------------------------------

    def _is_supervisor(self) -> bool:
        role = self.role.lower()
        if role not in {"executor", "supervisor"}:
            raise MultiAgentError(
                "only the Supervisor may perform this action",
                code="supervisor_only",
            )
        return True

    def _worker_dir(self, agent_task_id: str) -> Path:
        return self.agents_root / agent_task_id

    def _worker_workspace(self, agent_task_id: str) -> Path:
        record = self._tasks.get(agent_task_id)
        if record and record.get("workspace"):
            return Path(str(record["workspace"]))
        return self._worker_dir(agent_task_id) / "workspace"

    def _artifact_dir(self, agent_task_id: str) -> Path:
        return self._worker_dir(agent_task_id) / "artifacts"

    def _record_task(
        self,
        *,
        agent_task_id: str,
        assigned_agent: str,
        input_spec: Mapping[str, Any],
        status: str,
        parent_task_id: str | None = None,
    ) -> None:
        db.insert_agent_task(
            self.conn,
            task_id=agent_task_id,
            session_id=self.session_id,
            parent_task_id=parent_task_id,
            assigned_agent=assigned_agent,
            mode="multi-agent",
            status=status,
            input_spec_json=self.vault.scrub(
                json.dumps(input_spec, ensure_ascii=False, sort_keys=True)
            ),
        )
        self.conn.commit()

    # --- spawn_subagent ----------------------------------------------------

    def spawn(
        self,
        task: str,
        *,
        agent: str = "worker",
        context: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        self._is_supervisor()
        text = str(task or "").strip()
        if not text:
            raise ToolError("task must be a non-empty string", code="invalid_arguments")
        clean_agent = str(agent or "worker").strip() or "worker"
        active = [
            item
            for item in self._tasks.values()
            if item.get("status") == "running"
        ]
        if len(active) >= self._max_concurrent:
            raise MultiAgentError(
                f"max_concurrent_subagents ({self._max_concurrent}) reached",
                code="concurrency_limit",
            )
        agent_task_id = f"AT-{uuid.uuid4().hex[:10]}"
        worker_dir = self._worker_dir(agent_task_id)
        # The isolated worker workspace must live outside ``.delta_harness``:
        # PathGuard marks that state tree as never-write for tools.
        worker_ws = Path(tempfile.mkdtemp(prefix=f"delta-harness-{agent_task_id}-"))
        if worker_dir.exists():
            _safe_remove_tree(worker_dir)
        _copy_workspace(self.workspace, worker_ws)
        baseline = _snapshot_workspace(worker_ws)
        for digest in baseline.values():
            self.vault.allow_hash(digest)
        spec = {
            "task": self.vault.scrub(text).text,
            "agent": clean_agent,
            "context": dict(context or {}),
            "baseline": baseline,
        }
        self._record_task(
            agent_task_id=agent_task_id,
            assigned_agent=clean_agent,
            input_spec=spec,
            status="running",
            parent_task_id=self.parent_task_id,
        )
        record: dict[str, Any] = {
            "task_id": agent_task_id,
            "assigned_agent": clean_agent,
            "task": spec["task"],
            "status": "running",
            "workspace": str(worker_ws),
            "baseline": baseline,
            "artifacts": {},
            "conflicts": [],
        }
        self._tasks[agent_task_id] = record
        self._artifact_dir(agent_task_id).mkdir(parents=True, exist_ok=True)
        return record

    async def spawn_subagent(
        self,
        task: str,
        *,
        agent: str = "worker",
        context: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Spawn a worker subagent and run it in the background."""
        record = self.spawn(task, agent=agent, context=context)
        agent_task_id = record["task_id"]
        worker = asyncio.create_task(
            self._run_worker(agent_task_id, str(task), agent=agent, context=context)
        )
        self._workers[agent_task_id] = worker
        return record

    async def _run_worker(
        self,
        agent_task_id: str,
        task: str,
        *,
        agent: str,
        context: Mapping[str, Any] | None,
    ) -> None:
        record = self._tasks[agent_task_id]
        worker_ws = Path(record["workspace"])
        status = "completed"
        error_message: str | None = None
        summary = ""
        worker_tokens = 0
        artifacts: dict[str, dict[str, Any]] = {}
        try:
            summary, _ = await self._execute_worker(
                agent_task_id,
                worker_ws,
                task,
                context or {},
                agent=str(record.get("assigned_agent") or "worker"),
            )
            artifacts = self._collect_artifacts(
                agent_task_id, worker_ws, record["baseline"]
            )
            record["artifacts"] = artifacts
            summary = sanitize_untrusted_text(str(summary or ""))
            record["summary"] = summary
            worker_tokens = int(record.get("worker_tokens", 0) or 0)
            self._record_worker_usage(agent_task_id, worker_tokens)
            if not artifacts and not summary:
                summary = "worker selesai tanpa perubahan"
            db.update_agent_task(
                self.conn,
                agent_task_id,
                status="completed",
                output_payload_json=self.vault.scrub(
                    json.dumps(
                        {
                            "summary": summary,
                            "worker_tokens": worker_tokens,
                            "artifacts": {
                                path: {
                                    "change": meta["change"],
                                    "base_sha256": meta.get("base_sha256"),
                                    "sha256": meta["sha256"],
                                }
                                for path, meta in artifacts.items()
                            },
                            "changes": sorted(artifacts.keys()),
                        },
                        ensure_ascii=False,
                        sort_keys=True,
                    )
                ),
                completed=True,
            )
            self.conn.commit()
        except Exception as exc:  # worker failure must not crash supervisor
            status = "failed"
            error_message = self.vault.scrub(f"{type(exc).__name__}: {exc}").text
            db.update_agent_task(
                self.conn,
                agent_task_id,
                status="failed",
                output_payload_json=self.vault.scrub(
                    json.dumps(
                        {
                            "summary": self.vault.scrub(summary).text,
                            "worker_tokens": worker_tokens,
                            "artifacts": {
                                path: {
                                    "change": meta["change"],
                                    "base_sha256": meta.get("base_sha256"),
                                    "sha256": meta["sha256"],
                                }
                                for path, meta in artifacts.items()
                            },
                            "changes": sorted(artifacts.keys()),
                            "error": error_message,
                        },
                        ensure_ascii=False,
                        sort_keys=True,
                    )
                ),
                error_message=self.vault.scrub(error_message),
                completed=True,
            )
            self.conn.commit()
        finally:
            record["status"] = status
            if error_message:
                record["error"] = error_message
            self.locks.release_all(task_id=agent_task_id)
            # Artifacts are already persisted inside .delta_harness/agents/<id>;
            # the temporary isolated copy can be removed immediately.
            _safe_remove_tree(worker_ws)

    def _worker_system_prompt(self, agent: str) -> str:
        return (
            f"You are DeltaHarness worker subagent '{agent}' in multi-agent mode. "
            "You work only inside your isolated workspace copy. Make the smallest "
            "scoped edits needed, use tools with relative paths, and finish with a "
            "concise summary of files changed and verification performed."
        )

    def _record_worker_usage(self, agent_task_id: str, total_tokens: int) -> None:
        """Record worker token cost in the usage telemetry DB when available.

        Gate v0.6 needs per-task token cost compared with a single-agent run;
        the worker LLM calls are billed to the same user key, so telemetry must
        account for them.  ``source`` stays ``delta_harness`` with
        ``agent_tier='worker'`` and ``request_id`` scoped to the worker task.
        """
        if total_tokens <= 0:
            return
        usage_db_path = getattr(self.client, "usage_db_path", None)
        if not usage_db_path:
            return
        try:
            from delta_harness.router import NineRouterClient

            # A real router client already records every worker LLM call in its
            # own telemetry DB; avoid double counting.  Test/fake clients that
            # do not record usage get one synthetic estimated row per task.
            if isinstance(self.client, NineRouterClient):
                return
            usage_db_path = getattr(self.client, "usage_db_path", None)
            if not usage_db_path:
                return
            db.init_global_usage_db(Path(usage_db_path))
            conn = db.connect(Path(usage_db_path))
            try:
                model_id = str(
                    getattr(self.client, "active_model_id", "") or "worker"
                )
                provider = str(
                    getattr(self.client, "active_provider_key", "") or "worker"
                )
                # Harness-generated correlation handles must remain stable in
                # telemetry (random hex suffixes can otherwise trip entropy
                # heuristics and break per-task attribution).
                request_id = f"worker-{agent_task_id}"
                self.vault.allow(agent_task_id)
                self.vault.allow(request_id)
                db.insert_usage_event(
                    conn,
                    request_id=request_id,
                    project_hash="multi-agent",
                    session_id=self.session_id,
                    execution_mode="multi-agent",
                    agent_tier="subagent",
                    provider=provider,
                    model_id=model_id,
                    source="delta_harness",
                    input_tokens=total_tokens,
                    cached_tokens=0,
                    output_tokens=0,
                    usage_status="estimated",
                    task_id=self.vault.scrub(agent_task_id),
                    lane="worker",
                    vault=self.vault,
                )
                conn.commit()
            finally:
                conn.close()
        except Exception:
            pass

    def _worker_tools(self) -> list[dict[str, Any]]:
        from delta_harness.tools.schemas import tool_schemas

        # Workers get the safe coding file tools plus blackboard access, but no
        # shell, web, delete, or supervisor-only merge_artifacts.
        allowed = {
            "read_file",
            "write_file",
            "replace_text",
            "read_zoom",
            "patch_symbol",
            "ripgrep",
            "glob",
            "list_dir",
            "inspect_receipt",
            "rehydrate_ref",
        }
        schemas = [
            schema
            for schema in tool_schemas()
            if str(schema.get("function", {}).get("name") or "") in allowed
        ]
        schemas.append(
            {
                "type": "function",
                "function": {
                    "name": "blackboard_read",
                    "description": "Read a shared key from the multi-agent blackboard.",
                    "parameters": {
                        "type": "object",
                        "properties": {"key": {"type": "string"}},
                        "required": ["key"],
                        "additionalProperties": False,
                    },
                },
            }
        )
        schemas.append(
            {
                "type": "function",
                "function": {
                    "name": "blackboard_write",
                    "description": "Write a shared key to the multi-agent blackboard.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "key": {"type": "string"},
                            "value": {},
                        },
                        "required": ["key", "value"],
                        "additionalProperties": False,
                    },
                },
            }
        )
        return schemas

    async def _execute_worker(
        self,
        agent_task_id: str,
        worker_ws: Path,
        task: str,
        context: Mapping[str, Any],
        *,
        agent: str = "worker",
    ) -> tuple[str, dict[str, Any]]:
        from delta_harness.tools.base import ephemeral_ledger
        from delta_harness.tools.path_guard import PathGuard

        if self.client is None or not hasattr(self.client, "chat"):
            # No LLM client injected: deterministic no-op worker used by tests.
            return "", {}
        worker_guard = PathGuard(worker_ws, config=self.config)
        worker_conn = ephemeral_ledger(f"{self.session_id}:{agent_task_id}")
        try:
            messages: list[dict[str, Any]] = [
                {"role": "system", "content": self._worker_system_prompt(agent)},
                {
                    "role": "user",
                    "content": self.vault.scrub(
                        json.dumps(
                            {
                                "task": task,
                                "context": dict(context or {}),
                                "workspace": "isolated copy; use relative paths",
                            },
                            ensure_ascii=False,
                            sort_keys=True,
                        )
                    ).text,
                },
            ]
            tools = self._worker_tools()
            summary = ""
            for _turn in range(_MAX_SUBAGENT_TURNS):
                result = await self.client.chat(
                    messages=[dict(message) for message in messages],
                    role="subagent",
                    tools=tools,
                    session_id=self.session_id,
                    project_hash="multi-agent",
                    task_id=agent_task_id,
                    execution_mode="multi-agent",
                    lane="worker",
                    stream=False,
                )
                content = str(getattr(result, "content", "") or "")
                usage = getattr(result, "usage", None)
                if usage is not None:
                    try:
                        self._tasks[agent_task_id]["worker_tokens"] = int(
                            self._tasks[agent_task_id].get("worker_tokens", 0) or 0
                        ) + int(getattr(usage, "input_tokens", 0) or 0) + int(
                            getattr(usage, "output_tokens", 0) or 0
                        )
                    except (TypeError, ValueError):
                        pass
                content_scrubbed = self.vault.scrub(
                    sanitize_untrusted_text(content)
                )
                raw_calls = getattr(result, "tool_calls", None) or []
                if not raw_calls:
                    summary = content_scrubbed.text
                    break
                normalized: list[dict[str, Any]] = []
                for call in raw_calls:
                    raw_call = call if isinstance(call, Mapping) else {}
                    fn = (
                        raw_call.get("function")
                        if isinstance(raw_call.get("function"), Mapping)
                        else {}
                    )
                    call_id = str(raw_call.get("id") or f"call_{uuid.uuid4().hex[:12]}")
                    args = fn.get("arguments")
                    arguments_text = (
                        args
                        if isinstance(args, str)
                        else json.dumps(args, ensure_ascii=False, sort_keys=True)
                    )
                    arguments_text = self.vault.scrub(arguments_text).text
                    name = str(fn.get("name") or "")
                    normalized.append(
                        {
                            "id": call_id,
                            "type": "function",
                            "function": {"name": name, "arguments": arguments_text},
                        }
                    )
                    tool_text = self._execute_worker_tool(
                        agent_task_id,
                        name,
                        arguments_text,
                        worker_guard=worker_guard,
                        worker_conn=worker_conn,
                        worker_ws=worker_ws,
                    )
                    result_scrubbed = self.vault.scrub(
                        wrap_untrusted_tool_result(name, call_id, tool_text)
                    )
                    messages.append(
                        {
                            "role": "assistant",
                            "content": content_scrubbed.text or None,
                            "tool_calls": normalized[-1:],
                        }
                    )
                    messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": call_id,
                            "name": name,
                            "content": result_scrubbed.text,
                        }
                    )
                if summary:
                    break
            else:
                summary = content_scrubbed.text
            return summary, {}
        finally:
            worker_conn.close()

    def _execute_worker_tool(
        self,
        agent_task_id: str,
        name: str,
        arguments_text: str,
        *,
        worker_guard: Any,
        worker_conn: sqlite3.Connection,
        worker_ws: Path,
    ) -> str:
        from delta_harness.cli import execute_tool_call
        from delta_harness.tools.base import ToolError as _ToolError

        try:
            parsed = json.loads(arguments_text) if arguments_text else {}
            if not isinstance(parsed, Mapping):
                raise ValueError("arguments must be a JSON object")
            arguments = dict(self.vault.scrub_value(dict(parsed)))
        except Exception as exc:
            return json.dumps(
                {"ok": False, "code": "invalid_json", "message": str(exc)},
                ensure_ascii=False,
                sort_keys=True,
            )
        if name == "blackboard_read":
            try:
                return blackboard_read(
                    str(arguments.get("key") or ""),
                    conn=self.conn,
                    session_id=self.session_id,
                    vault=self.vault,
                    config=self.config,
                    workspace=self.workspace,
                )
            except ToolError as exc:
                return json.dumps(
                    {"ok": False, "code": exc.code, "message": exc.message},
                    ensure_ascii=False,
                    sort_keys=True,
                )
        if name == "blackboard_write":
            try:
                return blackboard_write(
                    str(arguments.get("key") or ""),
                    arguments.get("value"),
                    conn=self.conn,
                    session_id=self.session_id,
                    vault=self.vault,
                    written_by_task_id=agent_task_id,
                    config=self.config,
                    workspace=self.workspace,
                )
            except ToolError as exc:
                return json.dumps(
                    {"ok": False, "code": exc.code, "message": exc.message},
                    ensure_ascii=False,
                    sort_keys=True,
                )
        if name not in {
            "read_file",
            "write_file",
            "replace_text",
            "read_zoom",
            "patch_symbol",
            "ripgrep",
            "glob",
            "list_dir",
            "inspect_receipt",
            "rehydrate_ref",
        }:
            return json.dumps(
                {
                    "ok": False,
                    "code": "worker_tool_forbidden",
                    "message": f"tool {name!r} is not allowed for worker subagents",
                },
                ensure_ascii=False,
                sort_keys=True,
            )
        # Hold the lock for the whole worker lifetime (released in _run_worker
        # finally), not per tool call: two live workers cannot write the same
        # target file concurrently and a failed tool call does not leave a
        # stale lock behind.
        target_rel = str(arguments.get("path") or "")
        canonical_target = ""
        if name in {"write_file", "replace_text", "patch_symbol"} and target_rel:
            candidate = Path(target_rel)
            if candidate.is_absolute():
                try:
                    candidate = candidate.resolve().relative_to(worker_ws.resolve())
                except (OSError, ValueError):
                    candidate = Path("__outside__")
            main_target = self.workspace / candidate
            canonical_target = os.path.normcase(str(main_target.resolve()))
            try:
                self.locks.acquire(
                    canonical_target,
                    task_id=agent_task_id,
                    base_sha256="",
                )
            except MultiAgentError as exc:
                return json.dumps(
                    {"ok": False, "code": exc.code, "message": exc.message},
                    ensure_ascii=False,
                    sort_keys=True,
                )
        try:
            result = execute_tool_call(
                name,
                arguments,
                path_guard=worker_guard,
                vault=self.vault,
                conn=worker_conn,
                session_id=f"{self.session_id}:{agent_task_id}",
                config=self.config,
                workspace=worker_ws,
                confirm_fn=lambda prompt: False,
                lane="worker",
                mode="coding",
            )
            return str(result)
        except _ToolError as exc:
            return json.dumps(
                {"ok": False, "code": exc.code, "message": exc.message},
                ensure_ascii=False,
                sort_keys=True,
            )

    # --- Artifacts / merge -------------------------------------------------

    def _collect_artifacts(
        self,
        agent_task_id: str,
        worker_ws: Path,
        baseline: Mapping[str, str],
    ) -> dict[str, dict[str, Any]]:
        changes = _collect_changes(baseline, worker_ws)
        artifact_root = self._artifact_dir(agent_task_id)
        if os.path.lexists(artifact_root):
            _safe_remove_tree(artifact_root)
        artifact_root.mkdir(parents=True, exist_ok=True)
        artifacts: dict[str, dict[str, Any]] = {}
        for relative, meta in sorted(changes.items()):
            for digest in (meta.get("base_sha256"), meta.get("sha256")):
                if digest:
                    self.vault.allow_hash(str(digest))
            record: dict[str, Any] = {
                "change": meta["change"],
                "base_sha256": meta.get("base_sha256"),
                "sha256": meta["sha256"],
                "artifact_path": None,
            }
            if meta["change"] != "deleted" and meta["path"] is not None:
                source = Path(meta["path"])
                if (
                    _is_link_like(source)
                    or _is_hardlinked_file(source)
                    or not source.is_file()
                ):
                    raise MultiAgentError(
                        f"artifact source is not a regular workspace file: {relative}",
                        code="path_denied",
                    )
                data = source.read_bytes()
                if _hash_bytes(data) != meta.get("sha256"):
                    raise MultiAgentError(
                        f"artifact changed while collecting: {relative}",
                        code="artifact_corrupted",
                    )
                destination = artifact_root / Path(relative)
                if _is_link_like(destination.parent):
                    raise MultiAgentError(
                        f"artifact destination is a link: {relative}",
                        code="path_denied",
                    )
                destination.parent.mkdir(parents=True, exist_ok=True)
                if os.path.lexists(destination):
                    _safe_remove_tree(destination)
                destination.write_bytes(data)
                record["artifact_path"] = str(destination)
            artifacts[relative] = record
        return artifacts

    def _normalize_target(self, relative: str) -> str:
        rel = str(relative or "").replace("\\", "/")
        while rel.startswith("./"):
            rel = rel[2:]
        if (
            not rel
            or rel.startswith("/")
            or PurePosixPath(rel).is_absolute()
            or PureWindowsPath(rel).is_absolute()
            or ".." in PurePosixPath(rel).parts
        ):
            raise MultiAgentError(
                f"invalid artifact path: {relative!r}", code="path_denied"
            )
        return rel

    def _validate_merge_path(self, target: Path, relative: str) -> None:
        guard = self.path_guard
        if guard is None:
            raise MultiAgentError(
                "path_guard is required for merge", code="path_guard_required"
            )
        current = self.workspace
        for part in Path(relative).parts:
            current = current / part
            if _is_link_like(current):
                raise MultiAgentError(
                    f"refusing to merge through/onto a link: {relative}",
                    code="path_denied",
                )
        check = guard.check(target, operation="write")
        if check.denied:
            raise MultiAgentError(
                f"merge denied for {relative}: {check.reason}",
                code="path_denied",
            )
        if check.requires_confirmation:
            raise MultiAgentError(
                f"merge requires manual confirmation for protected path {relative}",
                code="confirmation_required",
            )
        if os.path.lexists(target) and (
            _is_link_like(target) or _is_hardlinked_file(target)
        ):
            raise MultiAgentError(
                f"refusing to merge through/onto a link: {relative}",
                code="path_denied",
            )

    def _ensure_merge_parent(self, target: Path, relative: str) -> None:
        current = self.workspace
        for part in Path(relative).parts[:-1]:
            current = current / part
            if _is_link_like(current):
                raise MultiAgentError(
                    f"refusing to merge through a link parent: {relative}",
                    code="path_denied",
                )
            if os.path.lexists(current):
                if not current.is_dir():
                    raise MultiAgentError(
                        f"merge parent is not a directory: {relative}",
                        code="path_denied",
                    )
                continue
            expected = current.resolve()
            check = self.path_guard.check(current, operation="write")
            if check.denied:
                raise MultiAgentError(
                    f"merge denied for {relative}: {check.reason}",
                    code="path_denied",
                )
            created = False
            try:
                current.mkdir()
                created = True
            except FileExistsError:
                pass
            if _is_link_like(current) or current.resolve() != expected:
                if created:
                    try:
                        os.rmdir(current)
                    except OSError:
                        pass
                raise MultiAgentError(
                    f"merge parent changed during creation: {relative}",
                    code="path_denied",
                )

    def _load_persisted_worker(self, row: Any) -> dict[str, Any]:
        """Rebuild an in-memory worker record from persisted agent_tasks."""
        agent_task_id = str(row["task_id"])
        baseline: dict[str, str] = {}
        artifacts: dict[str, dict[str, Any]] = {}
        try:
            input_spec = json.loads(str(row["input_spec_json"] or "{}"))
            raw_baseline = (
                input_spec.get("baseline")
                if isinstance(input_spec, Mapping)
                else None
            )
            if isinstance(raw_baseline, Mapping):
                baseline = {
                    str(key): str(value)
                    for key, value in raw_baseline.items()
                }
        except Exception:
            baseline = {}
        try:
            payload = json.loads(str(row["output_payload_json"] or "{}"))
            raw_artifacts = (
                payload.get("artifacts") if isinstance(payload, Mapping) else None
            )
            if isinstance(raw_artifacts, Mapping):
                artifact_root = self._artifact_dir(agent_task_id)
                for relative, meta in raw_artifacts.items():
                    if not isinstance(meta, Mapping):
                        continue
                    candidate = artifact_root / Path(str(relative))
                    artifacts[str(relative)] = {
                        "change": str(meta.get("change") or "modified"),
                        "base_sha256": meta.get("base_sha256"),
                        "sha256": meta.get("sha256"),
                        "artifact_path": (
                            str(candidate) if candidate.is_file() else None
                        ),
                    }
        except Exception:
            artifacts = {}
        return {
            "task_id": agent_task_id,
            "status": "completed",
            "artifacts": artifacts,
            "baseline": baseline,
        }

    def _merge_journal_path(self, agent_task_id: str) -> Path:
        return self._worker_dir(agent_task_id) / "merge-journal.json"

    def _merge_backup_dir(self, agent_task_id: str) -> Path:
        return self._worker_dir(agent_task_id) / "merge-backup"

    def _restore_merge_journal(
        self, agent_task_id: str, entries: list[dict[str, Any]]
    ) -> list[str]:
        """Restore workspace targets to their pre-merge state.

        All entries are preflighted before touching the workspace.  A missing
        or invalid backup for an ``existed=True`` entry fails closed so the
        journal and backup are preserved for operator recovery and the merge
        does not proceed as if recovery succeeded.
        """
        backup_dir = self._merge_backup_dir(agent_task_id).resolve()
        prepared: list[tuple[str, Path, bool, Path | None]] = []
        for entry in reversed(entries):
            relative = self._normalize_target(str(entry.get("relative") or ""))
            target = self.workspace / relative
            self._validate_merge_path(target, relative)
            existed = bool(entry.get("existed"))
            backup_file = str(entry.get("backup_file") or "")
            backup_path: Path | None = None
            if existed:
                if not backup_file:
                    raise MultiAgentError(
                        "cannot recover pending merge journal for "
                        f"{agent_task_id}: missing backup_file for {relative}",
                        code="merge_recovery_failed",
                    )
                candidate = (backup_dir / backup_file).resolve()
                if backup_dir not in candidate.parents:
                    raise MultiAgentError(
                        "cannot recover pending merge journal for "
                        f"{agent_task_id}: backup path escapes backup directory",
                        code="merge_recovery_failed",
                    )
                if not candidate.is_file() or _is_link_like(candidate):
                    raise MultiAgentError(
                        "cannot recover pending merge journal for "
                        f"{agent_task_id}: backup missing for {relative}",
                        code="merge_recovery_failed",
                    )
                backup_path = candidate
            prepared.append((relative, target, existed, backup_path))
        restored: list[str] = []
        for relative, target, existed, backup_path in prepared:
            if existed:
                assert backup_path is not None
                try:
                    data = backup_path.read_bytes()
                except OSError as exc:
                    raise MultiAgentError(
                        "cannot recover pending merge journal for "
                        f"{agent_task_id}: cannot read backup for {relative}: {exc}",
                        code="merge_recovery_failed",
                    ) from exc
                self._ensure_merge_parent(target, relative)
                self._validate_merge_path(target, relative)
                tmp = target.with_name(
                    target.name
                    + f".merge-restore-{agent_task_id}-{uuid.uuid4().hex[:8]}.tmp"
                )
                try:
                    with open_verified(
                        tmp,
                        "wb",
                        guard=self.path_guard,
                        operation="write",
                        confirmed=True,
                    ) as handle:
                        handle.write(data)
                    self._validate_merge_path(target, relative)
                    os.replace(tmp, target)
                finally:
                    if os.path.lexists(tmp):
                        _safe_remove_tree(tmp)
                restored.append(relative)
            else:
                if (
                    os.path.lexists(target)
                    and not _is_link_like(target)
                    and target.is_file()
                    and not _is_hardlinked_file(target)
                ):
                    os.unlink(target)
                    restored.append(relative)
        return restored

    def _recover_merge_journal(self, agent_task_id: str) -> None:
        journal_path = self._merge_journal_path(agent_task_id)
        if not journal_path.is_file():
            return
        try:
            payload = json.loads(journal_path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise MultiAgentError(
                f"cannot recover pending merge journal for {agent_task_id}: "
                f"invalid journal ({exc})",
                code="merge_recovery_failed",
            ) from exc
        if not isinstance(payload, dict) or not isinstance(payload.get("entries"), list):
            raise MultiAgentError(
                f"cannot recover pending merge journal for {agent_task_id}: "
                "invalid journal structure",
                code="merge_recovery_failed",
            )
        raw_entries = payload["entries"]
        if any(not isinstance(item, dict) for item in raw_entries):
            raise MultiAgentError(
                f"cannot recover pending merge journal for {agent_task_id}: "
                "invalid journal entry",
                code="merge_recovery_failed",
            )
        self._restore_merge_journal(agent_task_id, raw_entries)
        # Cleanup happens only after the workspace was restored successfully.
        if journal_path.is_file():
            journal_path.unlink()
        backup_dir = self._merge_backup_dir(agent_task_id)
        if backup_dir.exists():
            _safe_remove_tree(backup_dir)

    def _recover_pending_merge_journals(self) -> None:
        if not self.agents_root.is_dir():
            return
        for journal in sorted(
            self.agents_root.glob("*/merge-journal.json")
        ):
            task_id = journal.parent.name
            self._recover_merge_journal(task_id)

    def merge(
        self,
        task_id: str,
        *,
        strategy: str = "fail_on_conflict",
    ) -> dict[str, Any]:
        self._is_supervisor()
        self._recover_pending_merge_journals()
        agent_task_id = str(task_id or "").strip()
        record = self._tasks.get(agent_task_id)
        if record is None:
            # Allow merging a previously persisted completed worker in this
            # session (e.g. after resume) by reading its artifacts from disk.
            row = self.conn.execute(
                "SELECT * FROM agent_tasks WHERE task_id = ? AND session_id = ?",
                (agent_task_id, self.session_id),
            ).fetchone()
            if row is None:
                raise MultiAgentError(
                    f"unknown worker task: {agent_task_id}", code="unknown_task"
                )
            if str(row["status"]) != "completed":
                raise MultiAgentError(
                    f"worker task {agent_task_id} is not completed "
                    f"(status={row['status']})",
                    code="task_not_completed",
                )
            record = self._load_persisted_worker(row)
        if record.get("status") != "completed":
            raise MultiAgentError(
                f"worker task {agent_task_id} is not completed "
                f"(status={record.get('status')})",
                code="task_not_completed",
            )
        artifacts: dict[str, dict[str, Any]] = record.get("artifacts") or {}
        if not artifacts:
            # Rebuild artifacts from the isolated workspace if available.
            worker_ws = self._worker_workspace(agent_task_id)
            baseline = record.get("baseline") or {}
            if worker_ws.is_dir() and baseline:
                artifacts = self._collect_artifacts(
                    agent_task_id, worker_ws, baseline
                )
                record["artifacts"] = artifacts
        if strategy not in {"fail_on_conflict", "last_write_wins"}:
            raise ToolError(
                "strategy must be 'fail_on_conflict' or 'last_write_wins'",
                code="invalid_arguments",
            )
        merged: list[str] = []
        conflicts: list[dict[str, Any]] = []
        prepared: list[dict[str, Any]] = []
        artifact_root = self._artifact_dir(agent_task_id)
        worker_ws = self._worker_workspace(agent_task_id)
        # Validate roots without resolving through a junction/symlink: the
        # artifact root must stay inside the workspace state directory and
        # the worker workspace must itself be a non-link directory.
        artifact_root_canonical = _safe_canonical_root(
            artifact_root, anchor=self.workspace
        )
        if _has_link_component(worker_ws, anchor=worker_ws.parent):
            raise MultiAgentError(
                "refusing to use link/junction worker workspace",
                code="path_denied",
            )
        worker_ws_canonical = Path(
            os.path.realpath(os.path.abspath(worker_ws))
        )
        allowed_roots = [artifact_root_canonical, worker_ws_canonical]
        raw_allowed_roots = [
            Path(os.path.abspath(artifact_root)),
            Path(os.path.abspath(worker_ws)),
        ]
        # Validate every artifact (paths, links, regular files, hashes) before
        # touching the main workspace: a failure in any artifact aborts the
        # batch with zero partial writes.
        for relative_raw, meta in sorted(artifacts.items()):
            relative = self._normalize_target(relative_raw)
            target = self.workspace / relative
            self._validate_merge_path(target, relative)
            if meta.get("change") == "deleted":
                if os.path.lexists(target) and target.is_file():
                    merged.append(relative)
                prepared.append(
                    {"relative": relative, "target": target, "delete": True}
                )
                continue
            artifact_path = meta.get("artifact_path")
            candidates = []
            if artifact_path:
                candidates.append(Path(str(artifact_path)))
            candidates.append(artifact_root / Path(relative))
            candidates.append(worker_ws / Path(relative))
            source = next(
                (item for item in candidates if os.path.lexists(item)),
                None,
            )
            if source is None:
                raise MultiAgentError(
                    f"artifact for {relative} is missing", code="missing_artifact"
                )
            if _is_link_like(source) or _is_hardlinked_file(source) or not source.is_file():
                raise MultiAgentError(
                    f"artifact for {relative} is not a regular file",
                    code="path_denied",
                )
            raw_root = next(
                (
                    root
                    for root in raw_allowed_roots
                    if _lexically_within(source, root)
                ),
                None,
            )
            if raw_root is None:
                raise MultiAgentError(
                    f"artifact for {relative} escapes the artifact root",
                    code="path_denied",
                )
            if _has_link_component(source, anchor=raw_root):
                raise MultiAgentError(
                    f"artifact for {relative} traverses a link/junction",
                    code="path_denied",
                )
            resolved_source = Path(os.path.realpath(os.path.abspath(source)))
            if not any(
                _lexically_within(resolved_source, root)
                for root in allowed_roots
            ):
                raise MultiAgentError(
                    f"artifact for {relative} escapes the artifact root",
                    code="path_denied",
                )
            data = source.read_bytes()
            if _hash_bytes(data) != meta.get("sha256"):
                raise MultiAgentError(
                    f"artifact hash mismatch for {relative}", code="artifact_corrupted"
                )
            current_sha = (
                _hash_bytes(target.read_bytes())
                if os.path.lexists(target) and target.is_file()
                else None
            )
            base_sha = meta.get("base_sha256")
            if current_sha != base_sha and strategy != "last_write_wins":
                conflicts.append(
                    {
                        "path": relative,
                        "base_sha256": base_sha,
                        "current_sha256": current_sha,
                        "worker_sha256": meta.get("sha256"),
                    }
                )
            prepared.append(
                {
                    "relative": relative,
                    "target": target,
                    "delete": False,
                    "data": data,
                }
            )
        if conflicts:
            record["status"] = "conflict"
            record["conflicts"] = conflicts
            db.update_agent_task(
                self.conn,
                agent_task_id,
                status="conflict",
                error_message=self.vault.scrub(
                    "merge conflict: "
                    + ", ".join(str(item["path"]) for item in conflicts)
                ),
            )
            self.conn.commit()
            raise MultiAgentError(
                "merge conflict on "
                + ", ".join(str(item["path"]) for item in conflicts),
                code="merge_conflict",
            )
        merged_files: list[str] = []
        backup_dir = self._merge_backup_dir(agent_task_id)
        journal_path = self._merge_journal_path(agent_task_id)
        journal_entries: list[dict[str, Any]] = []
        try:
            if backup_dir.exists():
                _safe_remove_tree(backup_dir)
            for index, item in enumerate(prepared):
                relative = str(item["relative"])
                target = Path(item["target"])
                existed = (
                    os.path.lexists(target)
                    and not _is_link_like(target)
                    and target.is_file()
                    and not _is_hardlinked_file(target)
                )
                backup_file: str | None = None
                if existed:
                    backup_dir.mkdir(parents=True, exist_ok=True)
                    backup_file = f"backup-{index}.bin"
                    (backup_dir / backup_file).write_bytes(target.read_bytes())
                journal_entries.append(
                    {
                        "relative": relative,
                        "existed": bool(existed),
                        "backup_file": backup_file,
                    }
                )
            journal_path.parent.mkdir(parents=True, exist_ok=True)
            journal_path.write_text(
                json.dumps(
                    {"task_id": agent_task_id, "entries": journal_entries},
                    ensure_ascii=False,
                    sort_keys=True,
                ),
                encoding="utf-8",
            )
            for item in prepared:
                relative = str(item["relative"])
                target = Path(item["target"])
                self._validate_merge_path(target, relative)
                if item.get("delete"):
                    if (
                        os.path.lexists(target)
                        and not _is_link_like(target)
                        and target.is_file()
                        and not _is_hardlinked_file(target)
                    ):
                        os.unlink(target)
                        merged_files.append(relative)
                    continue
                data = bytes(item["data"])
                self._ensure_merge_parent(target, relative)
                self._validate_merge_path(target, relative)
                tmp = target.with_name(
                    target.name
                    + f".merge-{agent_task_id}-{uuid.uuid4().hex[:8]}.tmp"
                )
                try:
                    with open_verified(
                        tmp,
                        "wb",
                        guard=self.path_guard,
                        operation="write",
                        confirmed=True,
                    ) as handle:
                        handle.write(data)
                    self._validate_merge_path(target, relative)
                    os.replace(tmp, target)
                except Exception:
                    if os.path.lexists(tmp):
                        _safe_remove_tree(tmp)
                    raise
                merged_files.append(relative)
        except Exception:
            try:
                self._restore_merge_journal(agent_task_id, journal_entries)
            finally:
                if journal_path.is_file():
                    journal_path.unlink()
                if backup_dir.exists():
                    _safe_remove_tree(backup_dir)
            raise
        else:
            if journal_path.is_file():
                journal_path.unlink()
            if backup_dir.exists():
                _safe_remove_tree(backup_dir)
        self.locks.release_all(task_id=agent_task_id)
        db.update_agent_task(
            self.conn,
            agent_task_id,
            status="completed",
            output_payload_json=self.vault.scrub(
                json.dumps(
                    {
                        "merged": merged_files,
                        "strategy": strategy,
                        "content_trust": "untrusted",
                        "atomic_preflight": True,
                        "summary": record.get("summary", ""),
                        "artifacts": {
                            path: {
                                "change": meta.get("change", "modified"),
                                "base_sha256": meta.get("base_sha256"),
                                "sha256": meta.get("sha256"),
                            }
                            for path, meta in artifacts.items()
                        },
                    },
                    ensure_ascii=False,
                    sort_keys=True,
                )
            ),
            completed=True,
        )
        self.conn.commit()
        record["status"] = "merged"
        record["merged"] = merged_files
        return {
            "task_id": agent_task_id,
            "status": "merged",
            "merged_files": merged_files,
            "conflicts": [],
            "strategy": strategy,
            "content_trust": "untrusted",
            "atomic_preflight": True,
        }

    async def wait(self, task_id: str) -> dict[str, Any]:
        worker = self._workers.get(task_id)
        if worker is not None:
            try:
                await worker
            except Exception:
                pass
        return self._tasks.get(task_id, {})


# --- Tool-facing entrypoints -------------------------------------------------


def spawn_subagent(
    task: str,
    *,
    agent: str = "worker",
    context: Mapping[str, Any] | None = None,
    conn: sqlite3.Connection,
    session_id: str,
    workspace: str | os.PathLike[str],
    vault: LocalTokenVault,
    config: Mapping[str, Any] | None = None,
    client: Any = None,
    path_guard: Any = None,
    task_id: str | None = None,
    lane: str = "executor",
    **_: Any,
) -> str:
    """Tool executor for ``spawn_subagent`` (synchronous worker run)."""
    orchestrator = MultiAgentOrchestrator(
        conn=conn,
        session_id=session_id,
        workspace=Path(workspace),
        vault=vault,
        config=config,
        client=client,
        path_guard=path_guard,
        task_id=task_id,
        parent_task_id=task_id,
        role=lane,
    )
    record = orchestrator.spawn(task, agent=agent, context=context)

    async def _run() -> None:
        await orchestrator._run_worker(
            record["task_id"], task, agent=agent, context=context
        )

    try:
        asyncio.get_running_loop()
    except RuntimeError:
        asyncio.run(_run())
    else:
        # Inside an event loop, run in a fresh thread-safe loop.
        import concurrent.futures

        with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
            pool.submit(asyncio.run, _run()).result()
    final = orchestrator._tasks.get(record["task_id"], record)
    return json.dumps(
        {
            "task_id": final.get("task_id"),
            "status": final.get("status"),
            "assigned_agent": final.get("assigned_agent"),
            "artifacts": sorted((final.get("artifacts") or {}).keys()),
            "summary": sanitize_untrusted_text(str(final.get("summary", ""))),
            "summary_trust": "untrusted",
            "error": final.get("error"),
        },
        ensure_ascii=False,
        sort_keys=True,
    )


def merge_artifacts(
    task_id: str,
    *,
    strategy: str = "fail_on_conflict",
    conn: sqlite3.Connection,
    session_id: str,
    workspace: str | os.PathLike[str],
    vault: LocalTokenVault,
    config: Mapping[str, Any] | None = None,
    path_guard: Any = None,
    lane: str = "executor",
    **_: Any,
) -> str:
    """Tool executor for ``merge_artifacts`` (Supervisor only)."""
    if str(lane or "").lower() not in {"executor", "supervisor"}:
        raise ToolError(
            "only the Supervisor may merge artifacts", code="supervisor_only"
        )
    orchestrator = MultiAgentOrchestrator(
        conn=conn,
        session_id=session_id,
        workspace=Path(workspace),
        vault=vault,
        config=config,
        path_guard=path_guard,
        role=lane,
    )
    result = orchestrator.merge(task_id, strategy=strategy)
    return json.dumps(result, ensure_ascii=False, sort_keys=True)
