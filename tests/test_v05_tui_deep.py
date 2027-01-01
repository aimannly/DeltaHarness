"""Tests for Delta Cockpit Tahap 4 Deep Inspector (v0.5)."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import httpx
from rich.text import Text

from delta_harness import __version__
from delta_harness.cli import HarnessSession
from delta_harness.compiler import jit_rules
from delta_harness.compiler.vault import LocalTokenVault, ScrubbedText
from delta_harness.config import load_config
from delta_harness.ledger import db
from delta_harness.router import NineRouterClient, UsageMetrics
from delta_harness.tui import adapter as tui_adapter
from delta_harness.tui import events as ev
from delta_harness.tui import render
from delta_harness.tui.state import (
    CockpitState,
    FileLine,
    JitRuleView,
    LearningView,
    PlanHistoryView,
    ReceiptDetailView,
    RefDetailView,
    SubagentView,
    reduce_event,
)

CONFIG_PATH = Path(__file__).resolve().parent / "fixtures" / "harness.config.json"
GHP = "ghp_" + "A1b2C3d4E5f6G7h8I9j0K1l2M3n4O5p6Q7r8"
ALLOWED_GLYPHS = set(
    "Δ·→←↑↓•›├└─━│█░▌▐▀▄▼▓✦✧◦▘▝●►■×□√✓▸"
)


def _vault() -> LocalTokenVault:
    return LocalTokenVault(
        include_repo_git_shas=False, include_lockfile_hashes=False
    )


def _assert_supported_glyphs(value: str) -> None:
    for char in value:
        if ord(char) < 128:
            continue
        assert char in ALLOWED_GLYPHS, f"unsupported glyph {char!r} in {value!r}"


def _rich_state() -> CockpitState:
    state = CockpitState(snapshot_received=True)
    state.plan_id = "PLAN-01"
    state.plan_version = 2
    state.plan_status = "draft"
    state.plan_markdown = "Tujuan: perbaiki modul\nLangkah:\n1. edit a.py"
    state.plan_target_files = ["src/a.py"]
    state.plan_token_estimate = 120
    state.plan_awaiting_approval = True
    state.file_ledger = [
        FileLine(
            path="src/a.py",
            visible_ranges="1-20",
            zoom_level="L2",
            file_id="f01",
            hash_short="abcdef123456",
            rehydrate_count=2,
            in_active_context=False,
            last_seen_epoch=3,
        )
    ]
    state.ref_details = [
        RefDetailView(
            file_id="f01",
            path="src/a.py",
            visible_ranges="1-20",
            hash_short="abcdef123456",
            rehydrate_count=2,
            promote_pending=True,
            last_seen_epoch=3,
        )
    ]
    state.receipts = ["RCPT-01 | big.py: 400 lines"]
    state.receipt_details = [
        ReceiptDetailView(
            receipt_id="RCPT-01",
            tool_name="shell",
            header="RCPT-01 · shell · exit 1 · executor · epoch 2",
            pointer=(
                "[RCPT-01] shell: pytest -q | exit: 1\n"
                "summary: 2 failed | top_err: AssertionError@test.py:10\n"
                "raw_bytes: 8420 | compiled_bytes: 610"
            ),
            command="pytest -q",
            bytes_info="raw 8,420B → tier0 610B",
            created_at="2026-01-01T00:00:00.000Z",
            top_error="AssertionError@test.py:10",
            artifact_preview="FAILED test_add\nassert 1 == 2",
        )
    ]
    state.jit_details = [
        JitRuleView(
            card_id="AGENTS.md#core",
            source="AGENTS.md",
            title="Core",
            risk_level="high",
            body_preview="Always verify",
            active=True,
        ),
        JitRuleView(
            card_id="SECURITY.md#secrets",
            source="SECURITY.md",
            title="Secrets",
            risk_level="medium",
            body_preview="Never leak keys",
            active=False,
        ),
    ]
    state.plan_history = [
        PlanHistoryView(
            plan_id="PLAN-01",
            version=2,
            status="draft",
            targets="src/a.py, src/b.py",
            updated_at="2026-01-01T00:00:00.000Z",
            feedback="perbaiki target",
        ),
        PlanHistoryView(
            plan_id="PLAN-01",
            version=1,
            status="superseded",
            targets="src/a.py",
            updated_at="2025-12-31T00:00:00.000Z",
        ),
    ]
    state.checkpoint_meta = "AGENTS_CHECKPOINT.md · 123B · 2026-01-01T00:00:00Z"
    state.checkpoint_lines = ["## Ringkasan", "- task terakhir selesai"]
    state.learnings = [
        LearningView(
            learning_id="L-1",
            category="code_error",
            status="hot_md",
            hits=4,
            rule_line="Selalu cek sintaks sebelum patch",
        )
    ]
    state.subagents = [
        SubagentView(
            task_id="A-1",
            agent="explore",
            mode="explore",
            status="completed",
            summary="ringkasan eksplorasi",
        )
    ]
    return state


def test_deep_inspector_tabs_render_sections_and_aliases() -> None:
    state = _rich_state()
    assert render.normalize_inspector_tab("learnings") == "Learn"
    assert render.normalize_inspector_tab("checkpoint") == "Check"
    assert render.normalize_inspector_tab("subagent") == "Agent"
    assert render.normalize_inspector_tab("plan") == "Plan"

    plan = str(render.render_inspector(state, "Plan"))
    assert "PLAN ARTIFACT" in plan
    assert "PLAN-01 v2 · draft" in plan
    assert "menunggu approval" in plan
    assert "RIWAYAT PLAN" in plan
    assert "PLAN-01 v1 · superseded" in plan
    assert "feedback: perbaiki target" in plan
    _assert_supported_glyphs(plan)

    ledger = str(render.render_inspector(state, "Ledger"))
    assert "FILE LEDGER" in ledger
    assert "zoom L2 | visible 1-20" in ledger
    assert "id f01" in ledger
    assert "rehydrate 2" in ledger
    assert "REHYDRATE / REF" in ledger
    assert "[f01] src/a.py" in ledger
    assert "promote pending" in ledger
    _assert_supported_glyphs(ledger)

    receipts = str(render.render_inspector(state, "Receipts"))
    assert "RECEIPT DETAIL" in receipts
    assert "RCPT-01 · shell · exit 1" in receipts
    assert "cmd: pytest -q" in receipts
    assert "raw 8,420B → tier0 610B" in receipts
    assert "top_err: AssertionError@test.py:10" in receipts
    assert "FAILED test_add" in receipts
    _assert_supported_glyphs(receipts)

    learn = str(render.render_inspector(state, "Learn"))
    assert "AGENT_LEARNINGS" in learn
    assert "L-1 [code_error] hot_md hits=4" in learn
    assert "Selalu cek sintaks" in learn

    check = str(render.render_inspector(state, "Check"))
    assert "CHECKPOINT" in check
    assert "AGENTS_CHECKPOINT.md" in check
    assert "task terakhir selesai" in check

    agent = str(render.render_inspector(state, "Agent"))
    assert "SUBAGENT" in agent
    assert "A-1 · explore/explore · completed" in agent
    assert "ringkasan eksplorasi" in agent

    kapsul = str(render.render_inspector(state, "Kapsul"))
    assert "AGENTS.md#core" in kapsul
    assert "SECURITY.md#secrets" in kapsul

    # Deep tab row fits the compact 25-column inspector content width.
    deep_layout = render.inspector_deep_tab_layout()
    assert [label for label, _start, _end in deep_layout] == list(
        render.INSPECTOR_DEEP_TABS
    )
    assert deep_layout[-1][2] <= 25
    assert "Plan" in kapsul and "Learn" in kapsul and "Check" in kapsul and "Agent" in kapsul


def test_deep_inspector_empty_states_have_fallbacks() -> None:
    state = CockpitState()
    assert "(belum ada rencana)" in str(render.render_inspector(state, "Plan"))
    assert "(belum ada learning)" in str(render.render_inspector(state, "Learn"))
    assert "(belum ada checkpoint)" in str(render.render_inspector(state, "Check"))
    assert "(belum ada subagent)" in str(render.render_inspector(state, "Agent"))
    assert "(belum ada ref)" in str(render.render_inspector(state, "Ledger"))
    assert "(kosong)" in str(render.render_inspector(state, "Receipts"))


def test_reducer_maps_deep_snapshot_fields_with_scrubbed_text_only() -> None:
    vault = _vault()
    state = CockpitState()
    snapshot = ev.InspectionSnapshotEvent(
        capsule_pinned=vault.scrub("Pinned 1 tok"),
        capsule_frozen=vault.scrub("Frozen 2 tok"),
        capsule_window=vault.scrub("Window 3 tok"),
        pinned_hash=vault.scrub("hash"),
        epoch_number=2,
        context_limit=120_000,
        fence_tokens=100_000,
        total_tokens=6,
        budget_lines=(),
        file_ledger=(
            ev.FileLedgerRow(
                path=vault.scrub("src/a.py"),
                visible_ranges=vault.scrub("1-2"),
                zoom_level=vault.scrub("L2"),
                file_id=vault.scrub("f01"),
                hash_short=vault.scrub("abcdef123456"),
                rehydrate_count=2,
                in_active_context=False,
                last_seen_epoch=3,
            ),
        ),
        jit_rules=(vault.scrub("aktif 1 / tersedia 2"),),
        receipts=(vault.scrub("RCPT-01 | x"),),
        context_text=vault.scrub("konteks"),
        usage_text=vault.scrub("usage"),
        receipt_details=(
            ev.ReceiptDetail(
                receipt_id=vault.scrub("RCPT-01"),
                tool_name=vault.scrub("shell"),
                header=vault.scrub("RCPT-01 · shell"),
                pointer=vault.scrub("[RCPT-01] shell"),
                command=vault.scrub("pytest -q"),
                bytes_info=vault.scrub("raw 10B → tier0 5B"),
                created_at=vault.scrub("2026-01-01"),
                top_error=vault.scrub("err"),
                artifact_preview=vault.scrub("preview"),
            ),
        ),
        ref_details=(
            ev.RefDetail(
                file_id=vault.scrub("f01"),
                path=vault.scrub("src/a.py"),
                visible_ranges=vault.scrub("1-2"),
                hash_short=vault.scrub("abcdef123456"),
                rehydrate_count=2,
                promote_pending=True,
                last_seen_epoch=3,
            ),
        ),
        jit_details=(
            ev.JitRuleDetail(
                card_id=vault.scrub("AGENTS.md#core"),
                source=vault.scrub("AGENTS.md"),
                title=vault.scrub("Core"),
                risk_level=vault.scrub("high"),
                body_preview=vault.scrub("Always verify"),
                active=True,
            ),
        ),
        plan_history=(
            ev.PlanHistoryRow(
                plan_id=vault.scrub("PLAN-01"),
                version=1,
                status=vault.scrub("draft"),
                targets=vault.scrub("src/a.py"),
                updated_at=vault.scrub("2026-01-01"),
                feedback=vault.scrub("revisi"),
            ),
        ),
        checkpoint_meta=vault.scrub("AGENTS_CHECKPOINT.md"),
        checkpoint_lines=(vault.scrub("## Ringkasan"),),
        learnings=(
            ev.LearningRow(
                learning_id=vault.scrub("L-1"),
                category=vault.scrub("code_error"),
                status=vault.scrub("hot_md"),
                hits=2,
                rule_line=vault.scrub("Cek sintaks"),
            ),
        ),
        subagents=(
            ev.SubagentRow(
                task_id=vault.scrub("A-1"),
                agent=vault.scrub("explore"),
                mode=vault.scrub("explore"),
                status=vault.scrub("completed"),
                summary=vault.scrub("ringkas"),
            ),
        ),
    )
    reduce_event(state, snapshot)
    assert state.file_ledger[0].file_id == "f01"
    assert state.file_ledger[0].rehydrate_count == 2
    assert state.file_ledger[0].in_active_context is False
    assert state.receipt_details[0].top_error == "err"
    assert state.ref_details[0].promote_pending is True
    assert state.jit_details[0].card_id == "AGENTS.md#core"
    assert state.plan_history[0].feedback == "revisi"
    assert state.checkpoint_lines == ["## Ringkasan"]
    assert state.learnings[0].hits == 2
    assert state.subagents[0].agent == "explore"

    # Raw strings are still rejected for deep fields.
    bad = ev.SubagentRow(
        task_id="A-2",  # type: ignore[arg-type]
        agent=vault.scrub("explore"),
        mode=vault.scrub("explore"),
        status=vault.scrub("completed"),
        summary=vault.scrub("x"),
    )
    bad_snapshot = ev.InspectionSnapshotEvent(
        **{
            **snapshot.__dict__,
            "subagents": (bad,),
        }
    )
    try:
        reduce_event(CockpitState(), bad_snapshot)
    except TypeError as exc:
        assert "subagents.task_id" in str(exc)
    else:  # pragma: no cover
        raise AssertionError("raw string accepted for deep snapshot field")


def test_deep_snapshot_collects_db_state_and_scrubs_checkpoint_and_receipt(
    tmp_path: Path,
) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    (ws / "AGENTS_CHECKPOINT.md").write_text(
        f"## Ringkasan\n- token bocor {GHP}\n- selesai\n", encoding="utf-8"
    )
    class _NoopClient:
        async def chat(self, **kwargs: Any) -> Any:
            raise AssertionError("snapshot test should not call the model")

        async def aclose(self) -> None:
            return None

    session = HarnessSession(
        config=load_config(CONFIG_PATH),
        config_path=CONFIG_PATH,
        workspace=ws,
        client=_NoopClient(),
        interactive=False,
        session_id="S-deep-snapshot",
        ledger_path=tmp_path / "ledger.db",
        usage_db_path=tmp_path / "usage.db",
    )
    try:
        vault = session.vault
        conn = session.conn
        session.jit_store = jit_rules.JitRuleStore.from_cards(
            [
                jit_rules.RuleCard(
                    source="AGENTS.md",
                    anchor="core",
                    title="Core",
                    body="Selalu verifikasi dengan tes.",
                    risk_level="high",
                    always_on=True,
                ),
                jit_rules.RuleCard(
                    source="SECURITY.md",
                    anchor="secrets",
                    title="Secrets",
                    body="Jangan bocorkan kunci.",
                    risk_level="medium",
                ),
            ],
            top_k=2,
        )
        db.insert_file_registry(
            conn,
            session_id=session.session_id,
            file_id="f01",
            canonical_path=vault.scrub("src/a.py"),
        )
        db.insert_file_blob(
            conn,
            session_id=session.session_id,
            content_sha256="a" * 64,
            content_scrubbed=vault.scrub("def a():\n    return 1\n"),
        )
        db.insert_file_ledger(
            conn,
            session_id=session.session_id,
            file_id="f01",
            content_sha256="a" * 64,
            zoom_level="L2",
            visible_line_ranges="1-2",
            lane="executor",
            in_active_context=0,
            rehydrate_count=2,
            last_seen_epoch=2,
        )
        db.insert_plan_artifact(
            conn,
            session_id=session.session_id,
            plan_id="PLAN-01",
            version=1,
            planner_model="planner-model",
            status="draft",
            target_files_json=vault.scrub('["src/a.py"]'),
            plan_markdown_scrubbed=vault.scrub("Tujuan: perbaiki a.py"),
            user_feedback_scrubbed=vault.scrub("tambahkan tes"),
            token_estimate=42,
        )
        db.insert_agent_learning(
            conn,
            learning_id="L-01",
            signature_hash="sig-1",
            category="code_error",
            scope_tags=vault.scrub("python"),
            rule_line_scrubbed=vault.scrub("Cek sintaks sebelum patch"),
            hits=3,
            tier_status="hot_md",
        )
        db.insert_agent_task(
            conn,
            task_id="A-01",
            session_id=session.session_id,
            assigned_agent="explore",
            mode="explore",
            input_spec_json=vault.scrub('{"question":"cari"}'),
            status="completed",
            output_payload_json=vault.scrub('{"summary":"ketemu"}'),
        )
        # Legacy/raw rows with a secret must still be scrubbed on read.
        conn.execute(
            "INSERT INTO action_receipts "
            "(receipt_id, session_id, epoch_number, tool_name, "
            "command_or_target, exit_code, summary_pointer, top_error, "
            "raw_bytes, compiled_bytes, artifact_scrubbed, lane) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                "RCPT-01",
                session.session_id,
                1,
                "shell",
                "pytest",
                1,
                f"[RCPT-01] shell: pytest | exit: 1\nsummary: gagal {GHP}",
                "AssertionError",
                100,
                20,
                f"raw output {GHP}",
                "executor",
            ),
        )
        conn.commit()

        snapshot = tui_adapter.collect_inspector_snapshot(session)
    finally:
        session.close()

    assert snapshot.file_ledger[0].file_id is not None
    assert snapshot.file_ledger[0].file_id.text == "f01"
    assert snapshot.file_ledger[0].rehydrate_count == 2
    assert snapshot.file_ledger[0].in_active_context is False
    assert snapshot.ref_details[0].promote_pending is False
    assert snapshot.receipt_details
    assert snapshot.receipt_details[0].receipt_id.text == "RCPT-01"
    assert "RCPT-01 · shell · exit 1" in snapshot.receipt_details[0].header.text
    assert "raw 100B → tier0 20B" in snapshot.receipt_details[0].bytes_info.text
    assert GHP not in snapshot.receipt_details[0].pointer.text
    assert GHP not in (snapshot.receipt_details[0].artifact_preview.text if snapshot.receipt_details[0].artifact_preview else "")
    assert snapshot.jit_details
    assert [item.card_id.text for item in snapshot.jit_details] == [
        "AGENTS.md#core",
        "SECURITY.md#secrets",
    ]
    assert snapshot.plan_history[0].plan_id.text == "PLAN-01"
    assert snapshot.plan_history[0].feedback is not None
    assert snapshot.plan_history[0].feedback.text == "tambahkan tes"
    assert snapshot.checkpoint_meta is not None
    assert "AGENTS_CHECKPOINT.md" in snapshot.checkpoint_meta.text
    checkpoint_text = "\n".join(line.text for line in snapshot.checkpoint_lines)
    assert "Ringkasan" in checkpoint_text
    assert GHP not in checkpoint_text
    assert "[SEC_" in checkpoint_text
    assert snapshot.learnings[0].learning_id.text == "L-01"
    assert snapshot.learnings[0].hits == 3
    assert snapshot.subagents[0].task_id.text == "A-01"
    assert "explore" in snapshot.subagents[0].agent.text
    assert snapshot.subagents[0].status.text == "completed"


def _make_pilot_app(tmp_path: Path, *, session_id: str = "S-deep-pilot"):
    from delta_harness.tui.app import CockpitApp

    ws = tmp_path / "ws"
    ws.mkdir(parents=True, exist_ok=True)
    (ws / "AGENTS_CHECKPOINT.md").write_text(
        "\n".join(f"baris checkpoint {i}" for i in range(80)) + "\n",
        encoding="utf-8",
    )

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        return httpx.Response(
            200,
            json={
                "id": "deep",
                "model": body["model"],
                "choices": [
                    {
                        "message": {"role": "assistant", "content": "ok"},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {"prompt_tokens": 10, "completion_tokens": 1},
            },
        )

    client = NineRouterClient(
        load_config(CONFIG_PATH),
        usage_db_path=tmp_path / "global_usage.db",
        vault=_vault(),
        transport=httpx.MockTransport(handler),
        retry_backoff_sec=0.0,
    )
    return CockpitApp(
        config_path=CONFIG_PATH,
        workspace=ws,
        client=client,
        session_id=session_id,
        ledger_path=tmp_path / "ledger.db",
        usage_db_path=tmp_path / "usage.db",
    )


async def _wait_until(predicate: Any, pilot: Any, timeout: float = 8.0) -> None:
    loop = asyncio.get_running_loop()
    deadline = loop.time() + timeout
    while not predicate():
        if loop.time() >= deadline:
            raise AssertionError("timed out waiting for cockpit state")
        await pilot.pause(0.05)


def test_pilot_deep_tabs_click_and_scrollable_inspector(tmp_path: Path) -> None:
    app = _make_pilot_app(tmp_path)

    async def run() -> None:
        async with app.run_test(size=(130, 30)) as pilot:
            await _wait_until(lambda: app.state.session_id == "S-deep-pilot", pilot)
            await pilot.pause(0.2)
            inspector = app.query_one("#inspector-pane")
            # Deep tabs via keyboard.
            for key, tab, marker in (
                ("ctrl+5", "Plan", "PLAN ARTIFACT"),
                ("ctrl+6", "Learn", "LEARNINGS"),
                ("ctrl+7", "Check", "CHECKPOINT"),
                ("ctrl+8", "Agent", "SUBAGENT"),
            ):
                await pilot.press(key)
                await pilot.pause(0.1)
                assert app.inspector_tab == tab
                assert marker in str(inspector.render())

            # Checkpoint content is long enough to scroll inside the inspector.
            await pilot.press("ctrl+7")
            await pilot.pause(0.1)
            assert inspector.max_scroll_y > 0
            assert inspector.scroll_y == 0
            assert app.scroll_inspector(5) is True
            await pilot.pause(0.05)
            assert inspector.scroll_y >= 4
            await pilot.press("pagedown")
            await pilot.pause(0.1)
            assert inspector.scroll_y >= 5
            before = inspector.scroll_y
            await pilot.press("pageup")
            await pilot.pause(0.1)
            assert inspector.scroll_y <= before
            # Switching tab resets scroll to the top.
            await pilot.press("ctrl+5")
            await pilot.pause(0.1)
            assert inspector.scroll_y == 0

            # Click the Agent tab on the deep tab row (rendered row 2 -> offset 3).
            agent_start = next(
                start
                for label, start, _end in render.inspector_deep_tab_layout()
                if label == "Agent"
            )
            await pilot.click(
                "#inspector-pane", offset=(2 + agent_start, 3)
            )
            await pilot.pause(0.15)
            assert app.inspector_tab == "Agent"

            composer = app.query_one("#composer")
            composer.value = "/exit"
            await pilot.press("enter")

    asyncio.run(run())
