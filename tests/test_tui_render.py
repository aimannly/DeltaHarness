"""Headless tests for Delta Cockpit Tahap A renderers and palette."""

from __future__ import annotations

from delta_harness.compiler.vault import LocalTokenVault
from delta_harness.tui import events as ev
from delta_harness.tui import palette
from delta_harness.tui import render
from delta_harness.tui.state import CockpitState, FileLine, RailEntry, reduce_event


def make_vault() -> LocalTokenVault:
    return LocalTokenVault(
        include_repo_git_shas=False, include_lockfile_hashes=False
    )


def _text(value: str) -> str:
    return make_vault().scrub(value).text


def test_palette_catalog_contains_only_real_commands_and_filters_queries() -> None:
    assert palette.command_names() == (
        "/context",
        "/usage",
        "/plan",
        "/build",
        "/planner",
        "/executor",
        "/swap",
        "/revise",
        "/cancel",
        "/handoff",
        "/new",
        "/explore",
        "/learnings",
        "/exit",
    )
    assert len(palette.COMMANDS) == len(set(palette.command_names())) == 14
    assert palette.palette_query_for_text("/") == ""
    assert palette.palette_query_for_text("/con") == "con"
    assert palette.palette_query_for_text("/etc/hosts") is None
    assert palette.palette_query_for_text("/plan dua\nbaris") is None
    assert palette.palette_query_for_text("halo") is None
    assert [c.name for c in palette.filter_commands("con")] == ["/context"]
    assert [c.name for c in palette.filter_commands("")] == list(
        palette.command_names()
    )
    assert palette.filter_commands("zzz-tidak-ada") == []
    assert palette.is_exact_command_text("/context") is True
    assert palette.is_exact_command_text("/plan audit repo") is True
    assert palette.is_exact_command_text("/con") is False
    assert palette.is_exact_command_text("/etc/hosts") is False


def test_render_top_bar_badges_connection_and_unknown_labels() -> None:
    state = CockpitState()
    text = str(render.render_top_bar(state))
    assert "DeltaHarness" in text
    assert "EXEC" in text
    assert "sesi tidak diketahui" in text
    assert "model tidak diketahui" in text
    assert "epoch tidak diketahui" in text
    assert "9Router: tidak diketahui" in text
    assert text.isascii()

    state.session_id = "S-42"
    state.model_id = "muse-ember"
    state.epoch_number = 3
    state.connection = "ok"
    text = str(render.render_top_bar(state))
    assert "sesi S-42" in text
    assert "model muse-ember" in text
    assert "epoch 3" in text
    assert "9Router: ok" in text

    state.lane = "planner"
    assert "PLAN" in str(render.render_top_bar(state))
    state.connection = "retry"
    assert "9Router: retry" in str(render.render_top_bar(state))
    state.connection = "error"
    assert "9Router: error" in str(render.render_top_bar(state))
    state.connection = "unknown"
    assert "9Router: tidak diketahui" in str(render.render_top_bar(state))


def test_render_status_bar_shows_context_cache_cost_turn_usage_and_busy_clock() -> None:
    state = CockpitState()
    text = str(render.render_status_bar(state))
    assert "Konteks tidak diketahui" in text
    assert "cache tidak diketahui" in text
    assert "estimasi Rp tidak diketahui" in text
    assert "turn 0" in text
    assert "usage: tidak diketahui" in text
    assert "siap" in text
    assert "Esc batalkan" not in text
    assert text.isascii()

    state.context_tokens = 2000
    state.context_limit = 100_000
    state.cache_ratio = 0.4
    state.session_cost_idr = 1234.5
    state.cost_unknown = False
    state.usage_status = "exact"
    state.turns_used = 2
    state.max_turns_per_task = 30
    rendered = str(render.render_status_bar(state))
    assert "Konteks [####------]" not in rendered  # 2% of a 10-cell bar
    assert "2000" not in rendered  # thousands separators are used
    assert "2,000/100,000" in rendered
    assert "2%" in rendered
    assert "cache 40.0%" in rendered
    assert "estimasi Rp 1,234.50" in rendered
    assert "turn 2/30" in rendered
    assert "usage: exact" in rendered

    state.busy = True
    busy = str(
        render.render_status_bar(state, spinner="\\", elapsed_seconds=1.25)
    )
    assert "\\ bekerja 1.2s" in busy
    assert "Esc batalkan" in busy
    assert "siap" not in busy

    strip = str(
        render.render_rail_strip(state, spinner="/", elapsed_seconds=0.5)
    )
    assert "T0 siap" in strip or "berjalan" in strip
    assert "/ bekerja 0.5s" in strip

    empty_strip = str(render.render_rail_strip(CockpitState()))
    assert "T0 siap" in empty_strip
    assert "epoch tidak diketahui" in empty_strip
    assert "belum ada aktivitas" in empty_strip


def test_render_narrow_top_and_status_bars_fit_columns() -> None:
    state = CockpitState()
    for width in (70, 60):
        usable = width - 2
        top = str(render.render_top_bar(state, width=width))
        lines = top.splitlines()
        assert len(lines) == 2
        assert all(len(line) <= usable for line in lines)
        for token in (
            "DeltaHarness",
            "EXEC",
            "sesi",
            "model",
            "epoch",
            "9Router: tidak diketahui",
        ):
            assert token in top
        assert top.isascii()

    state.session_id = "S-demo-cockpit"
    state.model_id = "kenari/muse-ember-1-1"
    state.epoch_number = 1
    state.connection = "ok"
    top = str(render.render_top_bar(state, width=70))
    lines = top.splitlines()
    assert len(lines) == 2
    assert all(len(line) <= 68 for line in lines)
    assert "sesi S-demo-cockpit" in top
    assert "model kenari/muse-ember-1-1" in top
    assert "epoch 1" in top
    assert "9Router: ok" in top

    state.context_tokens = 62_000
    state.context_limit = 120_000
    state.cache_ratio = 0.71
    state.session_cost_idr = 93.87
    state.usage_status = "exact"
    state.turns_used = 3
    state.max_turns_per_task = 30
    status = str(render.render_status_bar(state, width=70))
    lines = status.splitlines()
    assert len(lines) == 3
    assert all(len(line) <= 68 for line in lines)
    for token in (
        "Konteks",
        "cache 71.0%",
        "estimasi Rp 93.87",
        "turn 3/30",
        "usage: exact",
        "siap",
        "Shift+Enter/Ctrl+J",
    ):
        assert token in status

    state.busy = True
    unknown_busy_state = CockpitState(busy=True)
    for busy_state in (state, unknown_busy_state):
        busy = str(
            render.render_status_bar(
                busy_state, spinner="\\", elapsed_seconds=1.25, width=70
            )
        )
        lines = busy.splitlines()
        assert len(lines) == 3
        assert all(len(line) <= 68 for line in lines)
        assert "\\ bekerja 1.2s" in busy
        assert "Esc batalkan" in busy
        assert "siap" not in busy


def test_render_timeline_contains_turn_epoch_markers_zoom_patch_and_jit() -> None:
    vault = make_vault()
    state = CockpitState()
    events: list[ev.UIEvent] = [
        ev.UserMessageEvent(
            text=vault.scrub("audit [REF:src/app.py:1-5] [SEC_1]"),
            lane=vault.scrub("executor"),
        ),
        ev.ToolCallEvent(
            call_id=vault.scrub("c1"),
            tool_name=vault.scrub("read_zoom"),
            arguments=vault.scrub('{"path":"src/app.py","level":"L1"}'),
            lane=vault.scrub("executor"),
        ),
        ev.ToolResultEvent(
            call_id=vault.scrub("c1"),
            tool_name=vault.scrub("read_zoom"),
            text=vault.scrub("ringkasan [REF:src/app.py:1-5]"),
            ok=True,
            lane=vault.scrub("executor"),
        ),
        ev.ReceiptEvent(
            receipt_id=vault.scrub("RCPT-01"),
            tool_name=vault.scrub("read_file"),
            pointer=vault.scrub("RCPT-01 | big.txt: 10 lines"),
            lane=vault.scrub("executor"),
        ),
        ev.ToolCallEvent(
            call_id=vault.scrub("c2"),
            tool_name=vault.scrub("patch_symbol"),
            arguments=vault.scrub('{"path":"src/app.py","symbol":"add"}'),
            lane=vault.scrub("executor"),
        ),
        ev.ToolResultEvent(
            call_id=vault.scrub("c2"),
            tool_name=vault.scrub("patch_symbol"),
            text=vault.scrub(
                "patched src/app.py::add\n@@\n-old\n+new"
            ),
            ok=True,
            lane=vault.scrub("executor"),
        ),
        ev.EpochFlushEvent(
            lane=vault.scrub("executor"),
            from_epoch=1,
            to_epoch=2,
            reason=vault.scrub("context_limit"),
            saved_tokens_est=500,
        ),
        ev.InspectionSnapshotEvent(
            capsule_pinned=vault.scrub("Pinned 10 tok"),
            capsule_frozen=vault.scrub("Frozen 20 tok"),
            capsule_window=vault.scrub("Window 30 tok"),
            pinned_hash=vault.scrub("abcdef123456"),
            epoch_number=2,
            context_limit=120_000,
            fence_tokens=100_000,
            total_tokens=60,
            budget_lines=(vault.scrub("Cache hit: 40.0%"),),
            file_ledger=(
                ev.FileLedgerRow(
                    path=vault.scrub("src/app.py"),
                    visible_ranges=vault.scrub("1-5"),
                    zoom_level=vault.scrub("L1"),
                ),
            ),
            jit_rules=(
                vault.scrub("aktif 1 / tersedia 3"),
                vault.scrub("python-safe-edit"),
            ),
            receipts=(vault.scrub("RCPT-01 | big.txt: 10 lines"),),
            context_text=vault.scrub("Rincian konteks"),
            usage_text=vault.scrub("Usage 1 hari"),
        ),
    ]
    for event in events:
        reduce_event(state, event)

    assert state.snapshot_received is True
    assert state.jit_active_count == 1
    assert state.jit_available_count == 3
    assert state.jit_cards == ["python-safe-edit"]
    assert state.path_denied_count == 0

    timeline = str(render.render_timeline(state))
    assert "TIMELINE" in timeline
    assert timeline.isascii()
    assert "T1" in timeline
    assert "Epoch 2" in timeline
    assert "tool read_zoom" in timeline
    assert "ok read_zoom" in timeline
    assert "zoom src/app.py L1" in timeline
    assert "[REF:src/app.py:1-5]" in timeline
    assert "[SEC_1]" in timeline
    assert "receipt RCPT-01" in timeline
    assert "patch src/app.py::add (+1 -1)" in timeline
    assert "jit aktif 1/tersedia 3" in timeline
    assert "python-safe-edit" not in timeline
    # Turn header precedes the markers belonging to that turn.
    assert timeline.index("T1") < timeline.index("[REF:src/app.py:1-5]")

    # Repeated snapshots with the same JIT signature do not duplicate rail rows.
    reduce_event(state, events[-1])
    assert sum(1 for entry in state.rail if entry.kind == "jit") == 1

    # Very long timelines are capped and report hidden entries instead of growing.
    for index in range(120):
        state.rail.append(
            RailEntry(kind="warning", label="guard", detail=f"w{index}")
        )
    clipped = str(render.render_timeline(state))
    assert "entri lama tidak ditampilkan" in clipped


def test_render_timeline_turn_detail_fits_single_rail_line() -> None:
    vault = make_vault()
    state = CockpitState()
    reduce_event(
        state,
        ev.UserMessageEvent(
            text=vault.scrub(
                "Audit mod.py lalu perbaiki fungsi add; token uji rahasia: [SEC_01]"
            ),
            lane=vault.scrub("executor"),
        ),
    )
    state.turn_status[1] = True
    lines = str(render.render_timeline(state)).splitlines()
    assert lines[1].startswith("T1 [ok]")
    assert len(lines[1]) <= 28


def test_render_inspector_four_tabs_and_unknown_before_snapshot() -> None:
    initial = CockpitState()
    kapsul = str(render.render_inspector(initial, "Kapsul"))
    assert all(label in kapsul for label in render.INSPECTOR_TABS)
    assert "Kapsul 3-layer" in kapsul
    assert "total: tidak diketahui tok" in kapsul
    assert "fence: tidak diketahui" in kapsul
    assert "Pinned: tidak diketahui" in kapsul
    assert "File Ledger" in kapsul
    assert "JIT Rules" in kapsul
    assert "tidak diketahui" in kapsul

    state = CockpitState()
    state.snapshot_received = True
    state.epoch_number = 2
    state.inspector_total_tokens = 6000
    state.context_limit = 100_000
    state.fence_tokens = 100_000
    state.capsule_pinned = "Pinned 100 tok"
    state.capsule_frozen = "Frozen 200 tok"
    state.capsule_window = "Window 300 tok"
    state.pinned_hash = "abc123"
    state.budget_lines = ["Cache hit: 40.0%"]
    state.file_ledger = [FileLine("src/app.py", "1-20", "L2")]
    state.jit_rules = ["aktif 1 / tersedia 3", "python-safe-edit"]
    state.jit_active_count = 1
    state.jit_available_count = 3
    state.jit_cards = ["python-safe-edit"]
    state.receipts = ["RCPT-01 | big.txt: 10 lines"]
    state.secret_handles = ["[SEC_1]"]
    state.context_text = "Rincian konteks"
    state.usage_text = "Usage 1 hari: total 10.000 token"
    state.context_tokens = 6000
    state.cache_ratio = 0.4
    state.session_cost_idr = 12.5
    state.usage_status = "exact"

    kapsul = str(render.render_inspector(state, "Kapsul"))
    assert "Epoch: 2 | total: 6,000/100,000 tok | fence: 100000" in kapsul
    assert "Pinned: Pinned 100 tok" in kapsul
    assert "Frozen: Frozen 200 tok" in kapsul
    assert "Window: Window 300 tok" in kapsul
    assert "Hash: abc123" in kapsul
    assert "Cache hit: 40.0%" in kapsul
    assert "File Ledger: 1 file" in kapsul
    assert "JIT Rules: aktif 1 / tersedia 3: python-safe-edit" in kapsul
    assert "Receipts: 1 receipt" in kapsul
    assert "Token Vault: 1 handle ([SEC_1])" in kapsul

    ledger = str(render.render_inspector(state, "Ledger"))
    assert "File Ledger" in ledger
    assert "src/app.py" in ledger
    assert "zoom L2 | visible 1-20" in ledger

    receipts = str(render.render_inspector(state, "Receipts"))
    assert "Receipts" in receipts
    assert "RCPT-01 | big.txt: 10 lines" in receipts

    usage = str(render.render_inspector(state, "Usage"))
    assert "Konteks: 6,000" in usage
    assert "cache 40.0%" in usage
    assert "estimasi Rp 12.50" in usage
    assert "usage: exact" in usage
    assert "Usage 1 hari: total 10.000 token" in usage
    assert "tidak diketahui" in str(render.render_inspector(CockpitState(), "Usage"))

    # Unknown tab names fall back to Kapsul.
    assert str(render.render_inspector(state, "Nope")) == str(
        render.render_inspector(state, "Kapsul")
    )
    assert render.normalize_inspector_tab("ledger") == "Ledger"


def test_render_transcript_blocks_safe_markdown_path_denied_diff_and_warnings() -> None:
    markdown = str(
        render.render_assistant_markdown(
            "# Judul\n"
            "- **tebal** dan `kode`\n"
            "```python\nprint('[bold red]x[/bold red]')\n```\n"
            "[bold red]not markup[/bold red]"
        )
    )
    assert "Judul" in markdown
    assert "tebal" in markdown
    assert "**tebal**" not in markdown
    assert "--- python ---" in markdown
    assert "print('[bold red]x[/bold red]')" in markdown
    assert "[bold red]not markup[/bold red]" in markdown
    assert "not markup[/bold red]" in markdown

    live = str(render.render_stream_live("sebagian"))
    assert "Assistant> " in live and "sebagian" in live
    user = str(render.render_user_block("[red]halo[/red]"))
    assert "[red]halo[/red]" in user

    call = str(render.render_tool_call_block("read_zoom", '{"path":"a.py"}'))
    assert "[tool call read_zoom]" in call
    assert '{"path":"a.py"}' in call

    path_denied = str(
        render.render_tool_result_block(
            "write_file",
            '{"error":"path_denied","message":"outside workspace"}',
            ok=False,
        )
    )
    assert "path_denied" in path_denied
    assert "Path ditolak" in path_denied
    assert "outside workspace" in path_denied

    confirmation = str(
        render.render_tool_result_block(
            "shell",
            '{"error":"confirmation_denied","message":"manual confirmation"}',
            ok=False,
        )
    )
    assert "confirmation_denied" in confirmation
    assert "Konfirmasi ditolak" in confirmation

    patch_text = "patched a.py::add\n@@ -1 +1 @@\n-old = 1\n+new = 2"
    assert render.extract_diff_lines(patch_text) == [
        "@@ -1 +1 @@",
        "-old = 1",
        "+new = 2",
    ]
    assert render.diff_stats(patch_text) == (1, 1)
    result = str(render.render_tool_result_block("patch_symbol", patch_text, ok=True))
    assert "patched a.py::add" in result
    assert "+new = 2" not in result
    diff = str(render.render_diff_block(patch_text, "patch_symbol"))
    assert "DIFF patch_symbol (+1 -1)" in diff
    assert "-old = 1" in diff
    assert "+new = 2" in diff

    vault_block = str(render.render_vault_block(["[SEC_1]", "[SEC_2]"]))
    assert "[Token Vault]" in vault_block
    assert "2 handle" in vault_block
    assert "[SEC_1]" in vault_block and "[SEC_2]" in vault_block

    receipt = str(
        render.render_receipt_block("RCPT-01", "RCPT-01 | big.txt", "read_file")
    )
    assert "RCPT-01" in receipt and "read_file" in receipt

    budget = str(render.render_warning_block("budget", "80% budget terpakai"))
    assert "[budget]" in budget and "80%" in budget
    cache = str(render.render_warning_block("cache", "cache hit turun 40 poin"))
    assert "[cache]" in cache
    loop_guard = str(
        render.render_warning_block(
            "guard", "Loop Guard: error berulang", level="error"
        )
    )
    assert "[loop guard]" in loop_guard
    cancelled = str(
        render.render_warning_block(
            "session", "Turn dibatalkan oleh pengguna (Esc)."
        )
    )
    assert "[dibatalkan]" in cancelled

    retry = str(render.render_router_block("retry", "Router retry #2 HTTP 503"))
    assert "[router retry]" in retry and "503" in retry
    fallback = str(
        render.render_router_block("fallback", "Router fallback #3 model: m/b")
    )
    assert "[router fallback]" in fallback and "m/b" in fallback

    report = str(
        render.render_report_block("Rincian konteks", "baris satu\nbaris dua")
    )
    assert "[Rincian konteks]" in report
    assert "baris satu" in report and "baris dua" in report


def test_render_palette_windows_items_and_marks_selection() -> None:
    items = list(palette.COMMANDS)
    full = str(render.render_palette(items, selected_index=0, max_items=5))
    assert "Palet perintah" in full
    assert "/context" in full
    assert "/planner" in full
    assert "/learnings" not in full
    assert "9 perintah berikutnya" in full
    assert full.count("> ") >= 1

    middle = str(render.render_palette(items, selected_index=7, max_items=5))
    assert "perintah sebelumnya" in middle
    assert "perintah berikutnya" in middle
    assert "/revise" in middle
    assert "/learnings" not in middle
    tail = str(render.render_palette(items, selected_index=12, max_items=5))
    assert "/learnings" in tail
    assert "perintah sebelumnya" in tail
    # Only five command rows are rendered (plus header/indicators).
    row_count = sum(
        1
        for line in middle.splitlines()
        if line.startswith(("> ", "  /"))
    )
    assert row_count == 5

    empty = str(render.render_palette([], 0, "zzz"))
    assert "Tidak ada perintah yang cocok" in empty

    filtered = str(render.render_palette(palette.filter_commands("con"), 0, "con"))
    assert "/context" in filtered
    assert "/usage" not in filtered
