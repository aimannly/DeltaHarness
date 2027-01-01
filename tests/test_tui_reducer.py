"""Headless reducer and adapter tests for Delta Cockpit (FR-32 stage 1)."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from delta_harness.compiler.vault import LocalTokenVault, ScrubbedText
from delta_harness.tui import adapter as tui_adapter
from delta_harness.tui import events as ev
from delta_harness.tui import render
from delta_harness.tui.state import CockpitState, reduce_event


def make_vault() -> LocalTokenVault:
    return LocalTokenVault(
        include_repo_git_shas=False, include_lockfile_hashes=False
    )


def sample_events(vault: LocalTokenVault) -> list[ev.UIEvent]:
    return [
        ev.SessionInfoEvent(
            session_id=vault.scrub("S-1"),
            model_id=vault.scrub("m/x"),
            lane=vault.scrub("executor"),
            role=vault.scrub("executor"),
            context_limit=120_000,
            output_limit=16_000,
        ),
        ev.UserMessageEvent(
            text=vault.scrub("[red]halo[/red]"), lane=vault.scrub("executor")
        ),
        ev.StreamDeltaEvent(
            text=vault.scrub("jawaban "), lane=vault.scrub("executor")
        ),
        ev.StreamDeltaEvent(
            text=vault.scrub("stream"), lane=vault.scrub("executor")
        ),
        ev.ToolCallEvent(
            call_id=vault.scrub("c1"),
            tool_name=vault.scrub("read_file"),
            arguments=vault.scrub('{"path":"app.py"}'),
            lane=vault.scrub("executor"),
        ),
        ev.ToolResultEvent(
            call_id=vault.scrub("c1"),
            tool_name=vault.scrub("read_file"),
            text=vault.scrub("isi"),
            ok=True,
            lane=vault.scrub("executor"),
        ),
        ev.ReceiptEvent(
            receipt_id=vault.scrub("RCPT-01"),
            tool_name=vault.scrub("shell"),
            pointer=vault.scrub("RCPT-01 line"),
            lane=vault.scrub("executor"),
        ),
        ev.UsageEvent(
            model_id=vault.scrub("m/x"),
            lane=vault.scrub("executor"),
            usage_status=vault.scrub("exact"),
            input_tokens=1000,
            cached_tokens=400,
            output_tokens=100,
            context_limit=120_000,
            output_limit=16_000,
            turns_used=2,
            max_turns_per_task=30,
            task_budget_used=900.0,
            max_tokens_per_task=500_000,
            session_cost_idr=1.5,
            cost_unknown=False,
            currency=vault.scrub("IDR"),
            meter_lines=(vault.scrub("Konteks: 1000 / 120000 token"),),
        ),
        ev.EpochFlushEvent(
            lane=vault.scrub("executor"),
            from_epoch=1,
            to_epoch=2,
            reason=vault.scrub("context_limit"),
            saved_tokens_est=500,
        ),
        ev.RouterAttemptEvent(
            kind=vault.scrub("retry"),
            attempt=2,
            model_id=vault.scrub("m/x"),
            failed_model_id=vault.scrub("m/y"),
            reason=vault.scrub("HTTP 503"),
            line=vault.scrub("Router retry percobaan ke-2"),
            lane=vault.scrub("executor"),
        ),
        ev.TurnResultEvent(
            text=vault.scrub("jawaban stream"),
            streamed=True,
            failed=False,
            lane=vault.scrub("executor"),
        ),
    ]


def test_headless_reducer_builds_top_bar_transcript_rail_and_inspector() -> None:
    vault = make_vault()
    state = CockpitState()
    for item in sample_events(vault):
        reduce_event(state, item)

    assert state.session_id == "S-1"
    assert state.model_id == "m/x"
    assert state.lane == "executor"
    assert state.context_tokens == 1000
    assert state.context_limit == 120_000
    assert state.cache_ratio == pytest.approx(0.4)
    assert state.session_cost_idr == pytest.approx(1.5)
    assert state.usage_status == "exact"
    assert state.connection == "ok"
    assert state.epoch_number == 2
    assert state.busy is False
    assert state.turn_counter == 1

    kinds = [entry.kind for entry in state.transcript]
    assert "user" in kinds
    assert "assistant" in kinds
    assert "tool_call" in kinds
    assert "tool_result" in kinds
    assert "warning" in kinds  # router retry notice
    assistant = [e for e in state.transcript if e.kind == "assistant"]
    assert assistant[-1].text == "jawaban stream"
    assert assistant[-1].streaming is False
    # Streamed answer is kept once in the final transcript.
    assert sum("jawaban" in entry.text for entry in state.transcript) == 1

    rail_kinds = [entry.kind for entry in state.rail]
    assert "turn" in rail_kinds
    assert "tool" in rail_kinds
    assert "receipt" in rail_kinds
    assert "epoch" in rail_kinds
    assert "retry" in rail_kinds
    assert any("T1" == entry.label for entry in state.rail)
    assert any("RCPT-01" == entry.label for entry in state.rail)
    assert any("Epoch 2" == entry.label for entry in state.rail)

    snapshot = ev.InspectionSnapshotEvent(
        capsule_pinned=vault.scrub("Pinned 10 tok"),
        capsule_frozen=vault.scrub("Frozen 20 tok"),
        capsule_window=vault.scrub("Window 30 tok"),
        pinned_hash=vault.scrub("abc123"),
        epoch_number=2,
        context_limit=120_000,
        fence_tokens=100_000,
        total_tokens=60,
        budget_lines=(vault.scrub("Cache hit: 40.0%"),),
        file_ledger=(
            ev.FileLedgerRow(
                path=vault.scrub("src/app.py"),
                visible_ranges=vault.scrub("1-20"),
                zoom_level=vault.scrub("L2"),
            ),
        ),
        jit_rules=(vault.scrub("aktif 1 / tersedia 3"),),
        receipts=(vault.scrub("RCPT-01 pointer"),),
        context_text=vault.scrub("Rincian konteks"),
        usage_text=vault.scrub("Usage 1 hari"),
    )
    reduce_event(state, snapshot)
    assert state.capsule_pinned == "Pinned 10 tok"
    assert state.file_ledger[0].path == "src/app.py"
    assert state.file_ledger[0].visible_ranges == "1-20"
    assert state.jit_rules[0] == "aktif 1 / tersedia 3"
    assert state.budget_lines[0] == "Cache hit: 40.0%"
    assert state.inspector_total_tokens == 60


def test_reducer_rejects_raw_strings() -> None:
    state = CockpitState()
    with pytest.raises(TypeError):
        reduce_event(
            state,
            ev.UserMessageEvent(text="raw secret", lane="executor"),  # type: ignore[arg-type]
        )
    with pytest.raises(TypeError):
        reduce_event(
            state,
            ev.StreamDeltaEvent(text="raw", lane="executor"),  # type: ignore[arg-type]
        )
    with pytest.raises(TypeError):
        reduce_event(state, object())


def test_transcript_and_rail_are_bounded() -> None:
    vault = make_vault()
    state = CockpitState(
        max_transcript_entries=3, max_transcript_chars=40, max_rail_entries=4
    )
    for index in range(12):
        reduce_event(
            state,
            ev.UserMessageEvent(
                text=vault.scrub(f"pesan-{index} " + "x" * 20),
                lane=vault.scrub("executor"),
            ),
        )
    assert len(state.transcript) <= 3
    assert state.dropped_transcript_entries >= 9
    assert sum(len(item.text) for item in state.transcript) <= 40
    assert len(state.rail) <= 4
    assert state.dropped_rail_entries >= 8
    # Newest entry remains the tail and older entries were dropped, not the newest.
    assert "pesan-11" in state.transcript[-1].text


def test_reducer_keeps_streaming_tail_and_marks_reset_cancelled() -> None:
    vault = make_vault()
    state = CockpitState(max_transcript_chars=20)
    reduce_event(
        state,
        ev.StreamDeltaEvent(
            text=vault.scrub("A" * 15), lane=vault.scrub("executor")
        ),
    )
    reduce_event(
        state,
        ev.StreamDeltaEvent(
            text=vault.scrub("B" * 15), lane=vault.scrub("executor")
        ),
    )
    assert len(state.transcript) == 1
    assert len(state.transcript[0].text) <= 20
    assert state.transcript[0].text.endswith("B" * 5)
    reduce_event(
        state,
        ev.StreamResetEvent(
            reason=vault.scrub("http 503"),
            cancelled_partial=True,
            lane=vault.scrub("executor"),
        ),
    )
    assert "[dibatalkan]" in state.transcript[-1].text


def test_reducer_truncates_long_error_and_report_text() -> None:
    vault = make_vault()
    state = CockpitState(max_transcript_chars=60)
    reduce_event(
        state,
        ev.WarningEvent(text=vault.scrub("x" * 500), source="guard"),
    )
    assert len(state.transcript[-1].text) <= 60
    assert "dipotong" in state.transcript[-1].text
    reduce_event(
        state,
        ev.ReportEvent(
            title=vault.scrub("Usage"),
            text=vault.scrub("y" * 500),
            kind="usage",
        ),
    )
    assert len(state.transcript[-1].text) <= 60
    assert len(state.usage_text) == 500  # full scrubbed report kept for inspector


def test_reducer_tracks_zoom_patch_jit_errors_secrets_and_turns() -> None:
    vault = make_vault()
    state = CockpitState()
    reduce_event(
        state,
        ev.UserMessageEvent(
            text=vault.scrub("audit [SEC_1] [REF:src/a.py:1-2]"),
            lane=vault.scrub("executor"),
        ),
    )
    reduce_event(
        state,
        ev.UserMessageEvent(
            text=vault.scrub("ulang [SEC_1] [REF:src/a.py:1-2]"),
            lane=vault.scrub("executor"),
        ),
    )
    assert state.secret_handles == ["[SEC_1]"]
    assert sum(1 for entry in state.rail if entry.kind == "secret") == 1
    assert sum(1 for entry in state.rail if entry.kind == "ref") == 1

    reduce_event(
        state,
        ev.ToolCallEvent(
            call_id=vault.scrub("z1"),
            tool_name=vault.scrub("read_zoom"),
            arguments=vault.scrub('{"path":"src/a.py","level":"L2"}'),
            lane=vault.scrub("executor"),
        ),
    )
    zoom = [entry for entry in state.rail if entry.kind == "zoom"]
    assert [(entry.label, entry.detail) for entry in zoom] == [
        ("zoom", "src/a.py L2")
    ]
    reduce_event(
        state,
        ev.ToolResultEvent(
            call_id=vault.scrub("z1"),
            tool_name=vault.scrub("read_zoom"),
            text=vault.scrub("isi [SEC_2] [REF:src/a.py:1-2]"),
            ok=True,
            lane=vault.scrub("executor"),
        ),
    )
    assert state.secret_handles == ["[SEC_1]", "[SEC_2]"]

    reduce_event(
        state,
        ev.ToolCallEvent(
            call_id=vault.scrub("p1"),
            tool_name=vault.scrub("patch_symbol"),
            arguments=vault.scrub('{"path":"src/a.py","symbol_name":"add"}'),
            lane=vault.scrub("executor"),
        ),
    )
    reduce_event(
        state,
        ev.ToolResultEvent(
            call_id=vault.scrub("p1"),
            tool_name=vault.scrub("patch_symbol"),
            text=vault.scrub("patched src/a.py::add\n-old\n+new"),
            ok=True,
            lane=vault.scrub("executor"),
        ),
    )
    patch = [entry for entry in state.rail if entry.kind == "patch"]
    assert [(entry.label, entry.detail) for entry in patch] == [
        ("patch", "src/a.py::add (+1 -1)")
    ]

    for call_id, tool_name in (("w1", "write_file"), ("s1", "shell")):
        reduce_event(
            state,
            ev.ToolCallEvent(
                call_id=vault.scrub(call_id),
                tool_name=vault.scrub(tool_name),
                arguments=vault.scrub('{"path":"../x.txt"}'),
                lane=vault.scrub("executor"),
            ),
        )
    reduce_event(
        state,
        ev.ToolResultEvent(
            call_id=vault.scrub("w1"),
            tool_name=vault.scrub("write_file"),
            text=vault.scrub('{"error":"path_denied","message":"outside"}'),
            ok=False,
            lane=vault.scrub("executor"),
        ),
    )
    reduce_event(
        state,
        ev.ToolResultEvent(
            call_id=vault.scrub("s1"),
            tool_name=vault.scrub("shell"),
            text=vault.scrub(
                '{"error":"confirmation_denied","message":"manual"}'
            ),
            ok=False,
            lane=vault.scrub("executor"),
        ),
    )
    assert state.path_denied_count == 1
    results = [
        entry for entry in state.transcript if entry.kind == "tool_result"
    ]
    assert [(entry.tool_name, entry.error_code, entry.ok) for entry in results[-2:]] == [
        ("write_file", "path_denied", False),
        ("shell", "confirmation_denied", False),
    ]
    rail_results = [
        entry for entry in state.rail if entry.kind == "tool_result"
    ]
    assert (rail_results[-2].error_code, rail_results[-2].ok) == (
        "path_denied",
        False,
    )

    reduce_event(
        state,
        ev.TurnResultEvent(
            text=vault.scrub("selesai"),
            streamed=False,
            failed=False,
            lane=vault.scrub("executor"),
        ),
    )
    assert state.turn_status[2] is True
    assert state.last_turn_ok is True
    assert state.connection == "ok"
    assert any(
        entry.kind == "turn" and entry.label == "T2" and entry.ok is True
        for entry in state.rail
    )

    snapshot = ev.InspectionSnapshotEvent(
        capsule_pinned=vault.scrub("Pinned 1 tok"),
        capsule_frozen=vault.scrub("Frozen 2 tok"),
        capsule_window=vault.scrub("Window 3 tok"),
        pinned_hash=vault.scrub("hash"),
        epoch_number=2,
        context_limit=120_000,
        fence_tokens=100_000,
        total_tokens=6,
        budget_lines=(vault.scrub("Cache hit: 40.0%"),),
        file_ledger=(
            ev.FileLedgerRow(
                path=vault.scrub("src/a.py"),
                visible_ranges=vault.scrub("1-2"),
                zoom_level=vault.scrub("L2"),
            ),
        ),
        jit_rules=(
            vault.scrub("aktif 2 / tersedia 4"),
            vault.scrub("python-safe-edit"),
            vault.scrub("(catatan)"),
            vault.scrub("js-safe-edit"),
        ),
        receipts=(vault.scrub("RCPT-01 | x: 1 line"),),
        context_text=vault.scrub("konteks"),
        usage_text=vault.scrub("usage"),
    )
    assert state.snapshot_received is False
    reduce_event(state, snapshot)
    reduce_event(state, snapshot)
    assert state.snapshot_received is True
    assert state.jit_active_count == 2
    assert state.jit_available_count == 4
    assert state.jit_cards == ["python-safe-edit", "js-safe-edit"]
    jit_entries = [entry for entry in state.rail if entry.kind == "jit"]
    assert len(jit_entries) == 1
    assert jit_entries[0].detail == (
        "aktif 2 / tersedia 4: python-safe-edit, js-safe-edit"
    )

    reduce_event(
        state,
        ev.WarningEvent(
            text=vault.scrub("Budget 80% task terpakai"),
            source="budget",
            level="warning",
        ),
    )
    assert state.transcript[-1].kind == "warning"
    assert state.transcript[-1].title == "budget"
    assert any(entry.kind == "warning" for entry in state.rail)

    reduce_event(
        state,
        ev.UserMessageEvent(
            text=vault.scrub("tugas gagal"), lane=vault.scrub("executor")
        ),
    )
    reduce_event(
        state,
        ev.TurnResultEvent(
            text=vault.scrub("Loop Guard: error berulang pada tool"),
            streamed=False,
            failed=True,
            lane=vault.scrub("executor"),
        ),
    )
    assert state.turn_status[3] is False
    assert state.last_failed is True
    assert state.last_turn_ok is False
    assert state.transcript[-1].kind == "error"
    assert any(
        entry.kind == "loop_guard"
        and entry.label == "Loop Guard"
        and entry.ok is False
        for entry in state.rail
    )


def test_reducer_does_not_duplicate_answer_after_report_event() -> None:
    vault = make_vault()
    state = CockpitState()
    reduce_event(
        state,
        ev.UserMessageEvent(text=vault.scrub("halo"), lane=vault.scrub("executor")),
    )
    reduce_event(
        state,
        ev.StreamDeltaEvent(text=vault.scrub("jawaban akhir"), lane=vault.scrub("executor")),
    )
    reduce_event(state, ev.BusyEvent(busy=False))
    reduce_event(
        state,
        ev.ReportEvent(
            title=vault.scrub("Ringkasan tugas"),
            text=vault.scrub("Total: 100 token"),
            kind="report",
        ),
    )
    reduce_event(
        state,
        ev.TurnResultEvent(
            text=vault.scrub("jawaban akhir"),
            streamed=True,
            failed=False,
            lane=vault.scrub("executor"),
        ),
    )
    assistants = [e for e in state.transcript if e.kind == "assistant"]
    assert [entry.text for entry in assistants] == ["jawaban akhir"]
    assert assistants[0].streaming is False
    assert any(entry.kind == "report" for entry in state.transcript)
    # A later streamed turn starts clean instead of reusing the old answer.
    reduce_event(
        state,
        ev.UserMessageEvent(text=vault.scrub("lagi"), lane=vault.scrub("executor")),
    )
    reduce_event(
        state,
        ev.StreamDeltaEvent(text=vault.scrub("jawaban baru"), lane=vault.scrub("executor")),
    )
    reduce_event(
        state,
        ev.ReportEvent(
            title=vault.scrub("Ringkasan tugas"),
            text=vault.scrub("Total: 200 token"),
            kind="report",
        ),
    )
    reduce_event(
        state,
        ev.TurnResultEvent(
            text=vault.scrub("jawaban baru"),
            streamed=False,
            failed=False,
            lane=vault.scrub("executor"),
        ),
    )
    assistants = [e for e in state.transcript if e.kind == "assistant"]
    assert [entry.text for entry in assistants] == [
        "jawaban akhir",
        "jawaban baru",
    ]


def test_reducer_cancel_warning_marks_current_turn_failed() -> None:
    vault = make_vault()
    state = CockpitState()
    reduce_event(
        state,
        ev.UserMessageEvent(text=vault.scrub("lambat"), lane=vault.scrub("executor")),
    )
    reduce_event(
        state,
        ev.WarningEvent(
            text=vault.scrub("Turn dibatalkan oleh pengguna (Esc)."),
            source="session",
            level="warning",
        ),
    )
    assert state.last_failed is True
    assert state.last_turn_ok is False
    assert state.turn_status[1] is False
    turn_entry = next(entry for entry in state.rail if entry.kind == "turn")
    assert turn_entry.ok is False
    assert state.transcript[-1].kind == "warning"
    assert "dibatalkan" in state.transcript[-1].text


def test_adapter_extracts_receipt_markers_and_clears_scrubs() -> None:
    vault = make_vault()
    text = (
        "[RCPT-01] shell: echo | exit: 0\nother\n"
        "[RCPT-02] read_file: a | exit: n/a\n[RCPT-01] dup"
    )
    markers = tui_adapter.extract_receipt_markers(text)
    assert [m[0] for m in markers] == ["RCPT-01", "RCPT-02"]
    events = tui_adapter.make_receipt_events(
        vault, tool_name="shell", result_text=text, lane="executor"
    )
    assert all(isinstance(e.pointer, ScrubbedText) for e in events)
    assert events[0].receipt_id.text == "RCPT-01"

    # A real 3-line pointer keeps its summary, top error and byte counts.
    pointer = (
        "[RCPT-07] shell: pytest tests/auth -q --tb=short | exit: 1\n"
        "summary: 2 failed, 14 passed | top_err: http.ReadTimeout@router.py:84\n"
        "raw_bytes: 8420 | compiled_bytes: 610"
    )
    block = tui_adapter.extract_receipt_markers(pointer + "\nnote: extra")
    assert len(block) == 1
    assert block[0][0] == "RCPT-07"
    assert block[0][1] == pointer
    rendered = str(render.render_receipt_card(block[0][0], block[0][1], "shell"))
    assert "exit:1" in rendered
    assert "top_err:" in rendered
    assert "raw:8,420B → tier0:610B" in rendered


def test_adapter_session_info_extracts_gateway_endpoint_and_scrubs() -> None:
    vault = make_vault()
    session = SimpleNamespace(
        vault=vault,
        session_id="S-1",
        active_model_id="m/x",
        lane="executor",
        active_role="executor",
        binding=SimpleNamespace(context_limit=120_000, output_limit=8_000),
        config={"gateway": {"base_url": "http://localhost:20128/v1"}},
    )
    event = tui_adapter.make_session_info_event(session)
    assert event.gateway_endpoint is not None
    assert event.gateway_endpoint.text == "localhost:20128"
    assert event.provider is not None and event.provider.text == "9router"
    session.config = {"gateway": {"base_url": "https://router.example.com/v1"}}
    assert tui_adapter.make_session_info_event(session).gateway_endpoint.text == "router.example.com"
    session.config = {"gateway": {"base_url": "http://localhost:20128/v1?key=secret"}}
    assert "secret" not in tui_adapter.make_session_info_event(session).gateway_endpoint.text


def test_reducer_snapshot_layer_tokens_and_gateway_endpoint() -> None:
    vault = make_vault()
    state = CockpitState()
    reduce_event(
        state,
        ev.SessionInfoEvent(
            session_id=vault.scrub("S-1"),
            model_id=vault.scrub("m/x"),
            lane=vault.scrub("executor"),
            role=vault.scrub("executor"),
            context_limit=120_000,
            output_limit=8_000,
            gateway_endpoint=vault.scrub("20128"),
            provider=vault.scrub("9router"),
        ),
    )
    assert state.gateway_endpoint == "20128"
    top = str(render.render_top_bar(state))
    assert top.strip() == "Δ DeltaHarness v0.5"
    assert "●" not in top
    strip = str(render.render_composer_strip(state, provider="9router"))
    assert "9router" in strip and "BUILD" in strip and "m/x" in strip
    reduce_event(
        state,
        ev.InspectionSnapshotEvent(
            capsule_pinned=vault.scrub("Pinned 100 tok"),
            capsule_frozen=vault.scrub("Frozen 200 tok"),
            capsule_window=vault.scrub("Window 300 tok"),
            pinned_hash=vault.scrub("hash-full-12345678"),
            epoch_number=2,
            context_limit=120_000,
            fence_tokens=100_000,
            total_tokens=600,
            budget_lines=(),
            file_ledger=(),
            jit_rules=(),
            receipts=(),
            context_text=vault.scrub(""),
            usage_text=vault.scrub(""),
            pinned_tokens=100,
            frozen_tokens=200,
            window_tokens=300,
            pinned_hash_full=vault.scrub("hash-full-12345678"),
            tool_schema_tokens=50,
            tool_schema_count=4,
        ),
    )
    assert state.pinned_tokens == 100
    assert state.frozen_tokens == 200
    assert state.window_tokens == 300
    assert state.pinned_hash_full == "hash-full-12345678"
    assert state.tool_schema_tokens == 50
    kapsul = str(render.render_inspector(state, "Kapsul"))
    assert "hash hash-ful" in kapsul
    assert "sys + tool schema dikirim" in kapsul
    assert "4 schema · 150 tok" in kapsul
    assert "repo L0 + ledger  200 tok" in kapsul
    assert "turn delta + rcpt  300 tok" in kapsul
    assert "Total: 600 / 120k (0%)" in kapsul
