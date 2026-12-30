"""Headless tests for Delta Cockpit Tahap A renderers and palette."""

from __future__ import annotations

import io

from rich.console import Console
from rich.text import Text

from delta_harness.compiler.vault import LocalTokenVault
from delta_harness.tui import events as ev
from delta_harness.tui import palette
from delta_harness.tui import render
from delta_harness.tui.state import CockpitState, FileLine, RailEntry, reduce_event

ALLOWED_GLYPHS = set("Δ·→•›├└─│█░●►■×□√▌")


def make_vault() -> LocalTokenVault:
    return LocalTokenVault(
        include_repo_git_shas=False, include_lockfile_hashes=False
    )


def _text(value: str) -> str:
    return make_vault().scrub(value).text


def _assert_supported_glyphs(value: str) -> None:
    for char in value:
        if ord(char) < 128:
            continue
        assert char in ALLOWED_GLYPHS, f"unsupported glyph {char!r} in {value!r}"
    for forbidden in ("✓", "▶", "▸", "⚠", "❯", "✕", "…"):
        assert forbidden not in value


def _render_block(block: render.Block, width: int) -> list[str]:
    console = Console(
        file=io.StringIO(),
        width=width,
        force_terminal=False,
        color_system=None,
        record=True,
        markup=False,
        highlight=False,
    )
    console.print(block)
    return console.export_text().splitlines()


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
        "/model",
        "/mode",
        "/effort",
        "/connect",
        "/exit",
    )
    assert len(palette.COMMANDS) == len(set(palette.command_names())) == 18
    assert palette.palette_query_for_text("/") == ""
    assert palette.palette_query_for_text("/con") == "con"
    assert palette.palette_query_for_text("/etc/hosts") is None
    assert palette.palette_query_for_text("/plan dua\nbaris") is None
    assert palette.palette_query_for_text("halo") is None
    assert [c.name for c in palette.filter_commands("con")] == [
        "/context",
        "/connect",
    ]
    assert [c.name for c in palette.filter_commands("eff")] == ["/effort"]
    assert [c.name for c in palette.filter_commands("")] == list(
        palette.command_names()
    )
    assert palette.filter_commands("zzz-tidak-ada") == []
    assert palette.is_exact_command_text("/context") is True
    assert palette.is_exact_command_text("/effort high") is True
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
    assert "belum terhubung" in text
    assert "9router:" not in text
    _assert_supported_glyphs(text)

    state.session_id = "S-42"
    state.model_id = "muse-ember"
    state.epoch_number = 3
    state.provider = "openrouter"
    state.gateway_endpoint = "openrouter.ai"
    state.connection = "ok"
    text = str(render.render_top_bar(state))
    assert "S-42" in text
    assert "muse-ember" in text
    assert "epoch 3" in text
    assert "openrouter:openrouter.ai" in text
    assert "9router:" not in text

    state.gateway_endpoint = ""
    text = str(render.render_top_bar(state))
    assert "openrouter: ok" in text

    state.lane = "planner"
    state.gateway_endpoint = "openrouter.ai"
    text = str(render.render_top_bar(state))
    assert "PLAN" in text
    state.gateway_endpoint = ""
    state.connection = "retry"
    assert "openrouter: retry" in str(render.render_top_bar(state))
    state.connection = "error"
    assert "openrouter: error" in str(render.render_top_bar(state))
    state.connection = "unknown"
    assert "openrouter" in str(render.render_top_bar(state))
    state.provider = ""
    state.gateway_endpoint = ""
    state.connection = "unknown"
    assert "belum terhubung" in str(render.render_top_bar(state))


def test_render_status_bar_shows_context_cache_cost_turn_usage_and_busy_clock() -> None:
    state = CockpitState()
    text = str(render.render_status_bar(state))
    assert "ctx tidak diketahui" in text
    assert "cache tidak diketahui" in text
    assert "est Rp tidak diketahui" in text
    assert "turn 0" in text
    assert "usage: tidak diketahui" in text
    assert "Esc batalkan" not in text
    _assert_supported_glyphs(text)

    # With real values the wide bar fits the right-aligned key hints.
    state.context_tokens = 62_000
    state.context_limit = 120_000
    state.cache_ratio = 0.71
    state.session_cost_idr = 93.87
    state.cost_unknown = False
    state.usage_status = "exact"
    state.turns_used = 3
    state.max_turns_per_task = 30
    rendered = str(render.render_status_bar(state, width=134))
    assert len(rendered) <= 132
    assert "ctx 62k/120k (52%)" in rendered
    assert "█" in rendered and "░" in rendered
    assert "cache 71%" in rendered
    assert "est Rp 93,87" in rendered
    assert "turn 3/30" in rendered
    assert "usage: exact" in rendered
    assert "ctrl+b inspector" in rendered
    assert "ctrl+p cmds" in rendered
    assert "esc cancel" in rendered
    _assert_supported_glyphs(rendered)

    state.busy = True
    busy = str(
        render.render_status_bar(
            state, spinner="\\", elapsed_seconds=1.25, width=134
        )
    )
    assert "\\ bekerja 1.2s" in busy
    assert "Esc batalkan" in busy
    assert "ctrl+b inspector" not in busy
    _assert_supported_glyphs(busy)

    strip = str(
        render.render_rail_strip(state, spinner="/", elapsed_seconds=0.5)
    )
    assert "T0 siap" in strip or "berjalan" in strip
    assert "/ bekerja 0.5s" in strip
    _assert_supported_glyphs(strip)

    empty_strip = str(render.render_rail_strip(CockpitState()))
    assert "T0 siap" in empty_strip
    assert "epoch tidak diketahui" in empty_strip
    assert "belum ada aktivitas" in empty_strip


def test_render_footer_composer_header_and_compact_bars_fit_columns() -> None:
    state = CockpitState()
    footer = str(render.render_footer_text(state))
    assert "□ menunggu perintah berikutnya" in footer
    assert "cache prefix belum terkunci" in footer
    _assert_supported_glyphs(footer)

    state.pinned_hash = "a9c4f21b"
    footer = str(render.render_footer_text(state))
    assert "cache prefix terkunci" in footer
    assert "(hash a9c4f21b)" in footer
    narrow_footer = str(render.render_footer_text(state, width=60))
    assert len(narrow_footer) <= 60
    assert "cache prefix terkunci" in narrow_footer
    assert "(hash" not in narrow_footer

    state.busy = True
    busy_footer = str(
        render.render_footer_text(state, spinner="/", elapsed_seconds=0.5)
    )
    assert "/ bekerja 0.5s" in busy_footer
    assert "Esc batalkan" in busy_footer

    header = str(render.render_composer_header(state))
    assert "You ›" in header
    assert "[EXEC]" in header
    assert "Shift+Enter" in header
    assert "Ctrl+J" in header
    assert "ketik / untuk command" in header
    _assert_supported_glyphs(header)
    state.lane = "planner"
    assert "[PLAN]" in str(render.render_composer_header(state))

    empty = CockpitState()
    for width in (70, 60):
        usable = width - 2
        top = str(render.render_top_bar(empty, width=width))
        lines = top.splitlines()
        assert len(lines) == 2
        assert all(len(line) <= usable for line in lines)
        for token in (
            "DeltaHarness",
            "EXEC",
            "model",
            "epoch",
            "belum terhubung",
        ):
            assert token in top
        if width == 70:
            assert "sesi" in top
        _assert_supported_glyphs(top)

    state = CockpitState()
    state.session_id = "S-demo-cockpit"
    state.model_id = "kenari/test-executor"
    state.epoch_number = 1
    state.provider = "9router"
    state.connection = "ok"
    top = str(render.render_top_bar(state, width=70))
    lines = top.splitlines()
    assert len(lines) == 2
    assert all(len(line) <= 68 for line in lines)
    assert "S-demo-cockpit" in top
    assert "kenari/test-executor" in top
    assert "epoch 1" in top
    assert "9router: ok" in top

    state.context_tokens = 62_000
    state.context_limit = 120_000
    state.cache_ratio = 0.71
    state.session_cost_idr = 93.87
    state.cost_unknown = False
    state.usage_status = "exact"
    state.turns_used = 3
    state.max_turns_per_task = 30
    status = str(render.render_status_bar(state, width=70))
    lines = status.splitlines()
    assert len(lines) == 3
    assert all(len(line) <= 68 for line in lines)
    for token in (
        "ctx 62k/120k (52%)",
        "cache 71%",
        "est Rp 93,87",
        "turn 3/30",
        "usage: exact",
        "siap",
        "Shift+Enter/Ctrl+J",
    ):
        assert token in status
    _assert_supported_glyphs(status)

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
        _assert_supported_glyphs(busy)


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
            text=vault.scrub("patched src/app.py::add\n@@\n-old\n+new"),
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
            pinned_tokens=10,
            frozen_tokens=20,
            window_tokens=30,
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
    assert "T1" in timeline
    assert "Epoch 2" in timeline
    assert "├─ REF app" in timeline
    assert "SEC_01" in timeline
    assert "zoom" in timeline
    assert "RCPT01" in timeline
    assert "patch" in timeline
    assert "JIT #1" in timeline
    assert "python-safe-edit" not in timeline
    assert "T2 ·" in timeline and "ready" in timeline
    _assert_supported_glyphs(timeline)
    # Turn header precedes the markers belonging to that turn.
    assert timeline.index("T1") < timeline.index("REF app")
    # Compact labels do not repeat generic tool names.
    assert "tool read_zoom" not in timeline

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
    timeline = str(render.render_timeline(state))
    lines = timeline.splitlines()
    assert lines[0] == "TIMELINE"
    assert lines[2].startswith("T1 √")
    assert "SEC_01" in timeline
    assert "Epoch 1" not in timeline
    assert "ready" not in timeline or "T2 ·" in timeline
    assert all(len(line) <= 28 for line in lines)
    _assert_supported_glyphs(timeline)

    empty = str(render.render_timeline(CockpitState()))
    assert "Belum ada aktivitas." in empty


def test_render_inspector_four_tabs_and_unknown_before_snapshot() -> None:
    initial = CockpitState()
    kapsul = str(render.render_inspector(initial, "Kapsul"))
    assert "DELTA INSPECTOR" in kapsul
    assert "read-only" in kapsul
    assert all(label in kapsul for label in render.INSPECTOR_TABS)
    assert "ESGL 3-LAYER CAPSULE" in kapsul
    assert "1. Pinned" in kapsul
    assert "hash tidak diketahui" in kapsul
    assert "2. Frozen" in kapsul
    assert "epoch #tidak diketahui" in kapsul
    assert "3. Window" in kapsul
    assert "Total: tidak diketahui / tidak diketahui" in kapsul
    assert "JIT RULES ACTIVE" in kapsul
    assert "tidak diketahui" in kapsul
    _assert_supported_glyphs(kapsul)

    state = CockpitState()
    state.snapshot_received = True
    state.epoch_number = 2
    state.inspector_total_tokens = 42_000
    state.context_limit = 120_000
    state.fence_tokens = 15_800
    state.pinned_hash = "abcdef12"
    state.pinned_tokens = 4200
    state.tool_schema_tokens = 1000
    state.tool_schema_count = 9
    state.frozen_tokens = 11_600
    state.window_tokens = 26_200
    state.budget_lines = ["Cache hit: 40.0%"]
    state.file_ledger = [FileLine("src/app.py", "1-20", "L2")]
    state.jit_rules = ["aktif 1 / tersedia 3", "python-safe-edit"]
    state.jit_active_count = 1
    state.jit_available_count = 3
    state.jit_cards = ["python-safe-edit"]
    state.receipts = ["RCPT-01 | big.txt: 10 lines"]
    state.secret_handles = ["[SEC_1]"]
    state.context_tokens = 6000
    state.cache_ratio = 0.4
    state.session_cost_idr = 12.5
    state.usage_status = "exact"

    kapsul = str(render.render_inspector(state, "Kapsul"))
    assert "1. Pinned   hash abcdef12" in kapsul
    assert "sys + tool schema dikirim" in kapsul
    assert "9 schema · 5.2k tok" in kapsul
    assert "status: IMMUTABLE √" in kapsul
    # Narrow inspector label lines must fit 33 columns without folding.
    for line in kapsul.splitlines():
        if "Pinned" in line or "schema" in line or "tok" in line:
            if line.strip().startswith(("1. Pinned", "sys +", "9 schema", "status:")):
                assert len(line) <= 33, line
    assert "2. Frozen   epoch #2" in kapsul
    assert "repo L0 + ledger  11.6k tok" in kapsul
    assert "fence: 15.8k tok" in kapsul
    assert "3. Window   append-only" in kapsul
    assert "turn delta + rcpt  26.2k tok" in kapsul
    assert "Total: 42.0k / 120k (35%)" in kapsul
    assert "JIT RULES ACTIVE (1/3)" in kapsul
    assert "• python-safe-edit" in kapsul
    assert "BUDGET" in kapsul
    assert "Cache hit: 40.0%" in kapsul
    assert "FILE LEDGER   1 file" in kapsul
    assert "RECEIPTS      1 receipt" in kapsul
    assert "TOKEN VAULT   1 handle ([SEC_1])" in kapsul
    _assert_supported_glyphs(kapsul)

    ledger = str(render.render_inspector(state, "Ledger"))
    assert "FILE LEDGER" in ledger
    assert "src/app.py" in ledger
    assert "zoom L2 | visible 1-20" in ledger

    receipts = str(render.render_inspector(state, "Receipts"))
    assert "RECEIPTS" in receipts
    assert "RCPT-01 | big.txt: 10 lines" in receipts

    usage = str(render.render_inspector(state, "Usage"))
    assert "USAGE" in usage
    assert "Konteks: 6,000" in usage
    assert "cache 40%" in usage
    assert "estimasi Rp 12.50" in usage
    assert "usage: exact" in usage
    assert "tidak diketahui" in str(render.render_inspector(CockpitState(), "Usage"))

    # Unknown tab names fall back to Kapsul.
    assert str(render.render_inspector(state, "Nope")) == str(
        render.render_inspector(state, "Kapsul")
    )
    assert render.normalize_inspector_tab("ledger") == "Ledger"

    # Tabs sit on content row 1 (row 0 is the header) and click ranges cover
    # every label token.
    layout = render.inspector_tab_layout()
    assert [label for label, _start, _end in layout] == list(render.INSPECTOR_TABS)
    assert layout[0][1] == 0
    assert layout[-1][2] == len(" Kapsul  Ledger  Receipts  Usage ")


def test_render_transcript_cards_safe_markdown_errors_diff_and_receipts() -> None:
    markdown = str(
        render.render_assistant_markdown(
            "# Judul\n"
            "- **tebal** dan `kode`\n"
            "```python\nprint('[bold red]x[/bold red]')\n```\n"
            "[bold red]not markup[/bold red]"
        )
    )
    assert markdown.startswith("Assistant")
    assert "Judul" in markdown
    assert "tebal" in markdown
    assert "**tebal**" not in markdown
    assert "python" in markdown
    assert "print('[bold red]x[/bold red]')" in markdown
    assert "[bold red]not markup[/bold red]" in markdown
    assert "not markup[/bold red]" in markdown
    _assert_supported_glyphs(markdown)

    state = CockpitState(model_id="muse-ember", turn_counter=2)
    header_md = str(render.render_assistant_markdown("Halo", state=state))
    assert header_md.startswith("Assistant  muse-ember · T2")

    live = str(render.render_stream_live("sebagian", state=state))
    assert "Assistant" in live and "sebagian" in live
    _assert_supported_glyphs(live)

    user = str(render.render_user_block("[red]halo[/red]"))
    assert "You ›" in user and "[red]halo[/red]" in user
    user_card = render.render_user_card("[red]halo[/red]")
    assert isinstance(user_card, render.Block)
    assert user_card.bg == render.USER_BG
    assert user_card.bar == 2
    assert "[red]halo[/red]" in str(user_card)

    call = str(render.render_tool_call_block("read_zoom", '{"path":"a.py"}'))
    assert "read_zoom (a.py)" in call

    assert render._format_tool_arguments(
        "read_zoom", '{"path":"src/x.py","level":"L2","symbol":"add"}'
    ) == "src/x.py, level=L2, symbol=add"
    assert render._format_tool_arguments(
        "patch_symbol", '{"path":"mod.py","symbol_name":"add"}'
    ) == "mod.py, add"
    assert render._format_tool_arguments(
        "shell", '{"command":"pytest -q"}'
    ) == "cmd:pytest -q"
    assert render._format_tool_arguments(
        "write_file", '{"path":"mod.py","content":"x"}'
    ) == "mod.py"

    read_card = str(
        render.render_tool_card(
            "read_zoom",
            '{"path":"mod.py","level":"L2","symbol":"add"}',
            "L2 mod.py::add L1-L2 (function)\ndef add(a, b):\n    return a + b",
            token_estimate=62,
        )
    )
    assert "● read_zoom (mod.py, level=L2, symbol=add)" in read_card
    assert "62 tok" in read_card
    assert "def add" not in read_card

    ref_card = str(
        render.render_tool_card(
            "read_zoom",
            '{"path":"mod.py","level":"L2","symbol":"add"}',
            "[REF:f04#L1-120 | unchanged]",
            token_estimate=62,
        )
    )
    assert "[REF:f04#L1-120 | unchanged]" in ref_card

    patch_card = str(
        render.render_tool_card(
            "patch_symbol",
            '{"path":"mod.py","symbol_name":"add"}',
            "patched mod.py::add\n-    return a + b\n+    return a * b",
            token_estimate=38,
        )
    )
    assert "● patch_symbol (mod.py, add)" in patch_card
    assert "AST ok" in patch_card
    assert "38 tok" in patch_card
    assert "output" in patch_card
    assert "+    return a * b" not in patch_card

    path_denied = str(
        render.render_tool_card(
            "write_file",
            '{"path":"../escape.txt","content":"x"}',
            '{"error":"path_denied","message":"outside workspace"}',
            ok=False,
        )
    )
    assert "● write_file (../escape.txt)" in path_denied
    assert "path_denied" in path_denied
    assert "Path ditolak" in path_denied
    assert "outside workspace" in path_denied
    _assert_supported_glyphs(path_denied)

    confirmation = str(
        render.render_tool_card(
            "shell",
            '{"command":"rm -rf ."}',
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
    diff_card = render.render_diff_card(patch_text)
    assert diff_card is not None
    diff_text = str(diff_card)
    assert "- old = 1" in diff_text
    assert "+ new = 2" in diff_text
    assert diff_card.bg == render.DIFF_BG
    assert render.render_diff_card("patched only") is None

    vault_card = render.render_vault_card(["[SEC_01]", "[SEC_02]"])
    vault_text = str(vault_card)
    assert "Token Vault" in vault_text
    assert "2 nilai sensitif disensor" in vault_text
    assert "→ [SEC_01] [SEC_02]" in vault_text
    assert vault_card.bg == render.VAULT_BG
    user_vault = str(render.render_vault_block(["[SEC_01]"], source="user"))
    assert "input pengguna" in user_vault
    assert "output log" not in user_vault
    answer_vault = str(
        render.render_vault_block(["[SEC_01]"], source="assistant")
    )
    assert "jawaban model" in answer_vault
    assert "output log" not in answer_vault

    receipt = str(
        render.render_receipt_card(
            "RCPT-07",
            "[RCPT-07] shell: pytest tests/auth -q --tb=short | exit: 1\n"
            "summary: 2 failed, 14 passed | top_err: http.ReadTimeout@router.py:84\n"
            "raw_bytes: 8420 | compiled_bytes: 610",
        )
    )
    assert "► [RCPT-07]" in receipt
    assert 'cmd:"pytest tests/auth -q --tb=short"' in receipt
    assert "exit:1" in receipt
    assert "(2 failed, 14 passed)" in receipt
    assert "top_err:" in receipt
    assert "http.ReadTimeout@router.py:84" in receipt
    assert "raw:8,420B → tier0:610B" in receipt
    assert "(-92.8%)" in receipt
    _assert_supported_glyphs(receipt)

    budget = str(render.render_warning_card("budget", "80% budget terpakai"))
    assert "! budget" in budget and "80%" in budget
    cache = str(render.render_warning_card("cache", "cache hit turun 40 poin"))
    assert "! cache" in cache
    loop_guard = str(
        render.render_warning_card(
            "guard", "Loop Guard: error berulang", level="error"
        )
    )
    assert "! loop guard" in loop_guard
    cancelled = str(
        render.render_warning_card(
            "session", "Turn dibatalkan oleh pengguna (Esc)."
        )
    )
    assert "! dibatalkan" in cancelled

    retry = str(render.render_router_block("retry", "Router retry #2 HTTP 503"))
    assert "router retry" in retry and "503" in retry
    fallback = str(
        render.render_router_block("fallback", "Router fallback #3 model: m/b")
    )
    assert "router fallback" in fallback and "m/b" in fallback

    report = render.render_report_card("Rincian konteks", "baris satu\nbaris dua")
    assert isinstance(report, render.Block)
    assert "Rincian konteks" in str(report)
    assert "baris satu" in str(report) and "baris dua" in str(report)

    startup = render.render_startup_error("Session error: boom")
    assert "boom" in str(startup)

    assert str(render.render_tool_card("shell", '{"command":"ls"}', "", finished=False)).startswith("● shell")


def test_render_confirmation_header_vault_line_only_with_handle_and_no_prd_ref() -> None:
    from delta_harness.tui.confirmation import parse_confirmation_request

    plain = parse_confirmation_request(
        "Shell command requires manual confirmation (no OS sandbox in v0.1):\n"
        "  echo hello\n"
        "  timeout: 60s",
        cwd="/ws",
        request_id=1,
    )
    plain_body = str(render.render_confirmation_body(plain))
    assert "Konfirmasi Perintah Shell" in plain_body
    assert "tanpa sandbox OS" in plain_body
    assert "Vault:" not in plain_body
    assert "PRD §3.6" not in plain_body

    handled = parse_confirmation_request(
        "Shell command requires manual confirmation (no OS sandbox in v0.1):\n"
        "  echo [SEC_01]\n"
        "  timeout: 60s",
        cwd="/ws",
        request_id=2,
    )
    handled_body = str(render.render_confirmation_body(handled))
    assert "Vault:" in handled_body
    assert "[SEC_01]" in handled_body
    assert "PRD §3.6" not in handled_body


def test_block_renders_full_width_rows_with_gap_and_padding() -> None:
    text = Text("satu dua tiga empat lima enam tujuh delapan sembilan sepuluh")
    block = render.Block(
        text,
        accent=render.GREEN,
        bg=render.TOOL_BG,
        bar=2,
        gap_before=True,
        pad_bottom=1,
    )
    lines = _render_block(block, 20)
    assert lines[0] == " " * 20
    assert all(len(line) == 20 for line in lines)
    assert "▌" in lines[1]
    assert lines[1].startswith("▌ ")
    # Wrapped content rows and the explicit bottom padding are all padded.
    assert len(lines) >= 5
    assert lines[-1] == " " * 20
    combined = "\n".join(lines)
    assert "sepuluh" in combined

    no_bar = render.Block(Text("polos"), accent=None, bg=render.BG, bar=0, gap_before=False)
    lines = _render_block(no_bar, 12)
    assert lines == ["polos       "]

    # Literal Rich markup must stay visible as text.
    literal = render.render_user_block("[bold red]bukan markup[/bold red]")
    assert "[bold red]bukan markup[/bold red]" in str(literal)


def test_render_palette_windows_items_and_marks_selection() -> None:
    items = list(palette.COMMANDS)
    full = str(render.render_palette(items, selected_index=0, max_items=5))
    assert "Palet perintah" in full
    assert "/context" in full
    assert "/planner" in full
    assert "/learnings" not in full
    assert "13 perintah berikutnya" in full
    assert "› /context" in full
    _assert_supported_glyphs(full)

    middle = str(render.render_palette(items, selected_index=7, max_items=5))
    assert "perintah sebelumnya" in middle
    assert "perintah berikutnya" in middle
    assert "/revise" in middle
    assert "/learnings" not in middle
    tail = str(render.render_palette(items, selected_index=14, max_items=5))
    assert "/learnings" in tail
    assert "perintah sebelumnya" in tail
    # Only five command rows are rendered (plus header/indicators).
    row_count = sum(
        1
        for line in middle.splitlines()
        if line.startswith(("› ", "  /"))
    )
    assert row_count == 5

    empty = str(render.render_palette([], 0, "zzz"))
    assert "Tidak ada perintah yang cocok" in empty

    filtered = str(render.render_palette(palette.filter_commands("con"), 0, "con"))
    assert "/context" in filtered
    assert "/usage" not in filtered
