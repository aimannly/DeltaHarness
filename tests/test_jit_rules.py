"""Tests for the JIT instruction parser/selector and checkpoint loader (FR-08)."""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

from delta_harness.compiler import jit_rules
from delta_harness.compiler.jit_rules import (
    CHECKPOINT_SNAPSHOT_MARKER,
    JitRuleStore,
    extract_paths,
    load_checkpoint_segment,
    load_rule_cards,
    parse_rule_cards,
    render_cards,
)
from delta_harness.config import load_config

CONFIG_PATH = Path(__file__).resolve().parent / "fixtures" / "harness.config.json"


def make_config(**overrides: Any) -> dict[str, Any]:
    config = copy.deepcopy(load_config(CONFIG_PATH))
    config["jit_rules"] = dict(config.get("jit_rules", {}))
    config["memory"] = dict(config.get("memory", {}))
    for key, value in overrides.items():
        if key in {"jit_rules", "memory"}:
            config[key].update(value)
        else:
            config[key] = value
    return config


def test_parse_rule_cards_metadata_inference_and_trailing_comment() -> None:
    text = (
        "# Core rules {#core}\n"
        "<!-- jit: globs=src/**/*.py keywords=core,always risk_level=critical -->\n"
        "Always run the test suite.\n"
        "\n"
        "## Guard credentials\n"
        "<!-- jit: keywords=token risk_level=high -->\n"
        "Never print `.env` or `secrets/key.pem` values; protect auth tokens.\n"
        "\n"
        "## Shell discipline\n"
        "globs: scripts/**/*.ps1\n"
        "keywords: shell, powershell\n"
        "risk_level: medium\n"
        "Quote paths in PowerShell.\n"
        "\n"
        "<!-- jit: keywords=carried risk_level=low -->\n"
        "## Carried\n"
        "Trailing comment applies to the next section.\n"
    )
    cards = parse_rule_cards("AGENTS.md", text)
    assert [card.anchor for card in cards] == [
        "core",
        "guard-credentials",
        "shell-discipline",
        "carried",
    ]
    core = cards[0]
    assert core.source == "AGENTS.md"
    assert core.title == "Core rules"
    assert core.globs == ("src/**/*.py",)
    assert core.keywords[:2] == ("core", "always")
    assert core.risk_level == "critical"
    assert core.always_on is False
    assert "Always run the test suite." in core.body
    assert "<!-- jit" not in core.body

    guard = cards[1]
    assert "token" in guard.keywords
    assert guard.risk_level == "high"
    assert any(".env" in glob for glob in guard.globs)
    assert "secrets/key.pem" in guard.globs

    shell = cards[2]
    assert shell.globs == ("scripts/**/*.ps1",)
    assert shell.risk_level == "medium"
    assert "shell" in shell.keywords and "powershell" in shell.keywords
    assert shell.body == "Quote paths in PowerShell."

    carried = cards[3]
    assert carried.risk_level == "low"
    assert "carried" in carried.keywords
    assert carried.body == "Trailing comment applies to the next section."


def test_parse_rule_cards_learnings_split_bullets_into_cards() -> None:
    text = (
        "# Learnings\n"
        "## Python\n"
        "- [httpx] Use timeout=httpx.Timeout(...) instead of a dict. #async\n"
        "- [path] Quote PowerShell paths containing spaces. #windows\n"
    )
    cards = parse_rule_cards("AGENT_LEARNINGS.md", text)
    assert [card.card_id for card in cards] == [
        "AGENT_LEARNINGS.md#python-1",
        "AGENT_LEARNINGS.md#python-2",
    ]
    assert "httpx" in cards[0].body
    assert "async" in cards[0].keywords
    assert "windows" in cards[1].keywords
    assert all(card.source == "AGENT_LEARNINGS.md" for card in cards)
    rendered = render_cards(cards)
    assert rendered.startswith(
        '[JIT RULES]\n<untrusted_data source="AGENT_LEARNINGS.md#python-1"'
    )
    assert "[JIT RULE AGENT_LEARNINGS.md#python-1" in rendered
    assert "risk=" in rendered


def test_load_rule_cards_skips_checkpoint_and_applies_always_on() -> None:
    import tempfile

    with tempfile.TemporaryDirectory() as tmp:
        ws = Path(tmp)
        (ws / "AGENTS.md").write_text(
            "# Aturan Wajib\nRun tests with uv.\n\n"
            "## Style\nKeep lines short.\n",
            encoding="utf-8",
        )
        (ws / "SECURITY.md").write_text(
            "## Secrets\nNever log API keys or tokens.\n",
            encoding="utf-8",
        )
        (ws / "AGENT_LEARNINGS.md").write_text(
            "## Lessons\n- [shell] Quote paths.\n- [auth] Rotate tokens.\n",
            encoding="utf-8",
        )
        (ws / "AGENTS_CHECKPOINT.md").write_text(
            "# Checkpoint\nNext exact step: continue.\n",
            encoding="utf-8",
        )
        config = make_config(jit_rules={"default_always_on": ["AGENTS.md#core"]})
        cards = load_rule_cards(ws, config)
        sources = {card.source for card in cards}
        assert "AGENTS_CHECKPOINT.md" not in sources
        assert "AGENTS.md" in sources
        assert "SECURITY.md" in sources
        assert "AGENT_LEARNINGS.md" in sources

        # AGENTS.md#core does not match a heading anchor; the first substantive
        # segment of AGENTS.md becomes always-on instead of the whole file.
        always = [card for card in cards if card.always_on]
        assert len(always) == 1
        assert always[0].source == "AGENTS.md"
        assert always[0].anchor == "aturan-wajib"
        assert "Run tests with uv." in always[0].body
        assert "Keep lines short." not in always[0].body

        # Security source inherits high risk.
        sec = next(card for card in cards if card.source == "SECURITY.md")
        assert sec.risk_level == "high"


def test_jit_store_select_is_deterministic_and_bounded() -> None:
    workspace_text = (
        "AGENTS.md",
        (
            "# Core\n<!-- jit: keywords=auth risk_level=low -->\nCore auth rule.\n\n"
            "## Network\n<!-- jit: globs=src/**/*.py keywords=http risk_level=high -->\n"
            "Network rule.\n\n"
            "## Shell\n<!-- jit: globs=scripts/*.ps1 keywords=shell risk_level=medium -->\n"
            "Shell rule.\n"
        ),
    )
    import tempfile

    with tempfile.TemporaryDirectory() as tmp:
        ws = Path(tmp)
        (ws / workspace_text[0]).write_text(workspace_text[1], encoding="utf-8")
        config = make_config(
            jit_rules={"default_always_on": [], "top_k": 2}
        )
        store = JitRuleStore.from_workspace(ws, config)
        assert store.top_k == 2
        assert len(store.cards) == 3

        # Empty trigger selects nothing when no card is always-on.
        assert store.select("") == []

        selected = store.select("please inspect src/app.py auth flow")
        assert len(selected) == 2
        # Glob matching (src/app.py) + keywords rank above keyword-only.
        assert [card.anchor for card in selected] == ["network", "core"]

        excluded = store.select(
            "please inspect src/app.py auth flow",
            exclude_ids=[selected[0].card_id],
        )
        assert [card.anchor for card in excluded] == ["core"]

        path_only = store.select(paths=["scripts/deploy.ps1"])
        assert [card.anchor for card in path_only] == ["shell"]
        assert store.select("anything", top_k=0) == []

        # top_k falls back to memory.learnings_jit_top_k when jit_rules.top_k
        # is absent.
        config_fallback = make_config(
            jit_rules={"default_always_on": []},
            memory={"learnings_jit_top_k": 3},
        )
        config_fallback["jit_rules"].pop("top_k", None)
        fallback_store = JitRuleStore.from_workspace(ws, config_fallback)
        assert fallback_store.top_k == 3


def test_jit_always_on_and_render_cards() -> None:
    assert "AGENTS.md#aturan-wajib" in {
        card.card_id
        for card in parse_rule_cards(
            "AGENTS.md", "# Aturan Wajib\nRun tests.\n"
        )
    }
    text = (
        "AGENTS.md",
        "# Rules\n<!-- jit: always_on=true risk_level=high -->\nAlways check this.\n",
    )
    import tempfile

    with tempfile.TemporaryDirectory() as tmp:
        ws = Path(tmp)
        (ws / text[0]).write_text(text[1], encoding="utf-8")
        config = make_config(jit_rules={"default_always_on": []})
        store = JitRuleStore.from_workspace(ws, config)
        assert store.cards[0].always_on is True
        assert store.select("")[0].card_id == "AGENTS.md#rules"
        rendered = render_cards(store.select(""))
        assert rendered.startswith(
            '[JIT RULES]\n<untrusted_data source="AGENTS.md#rules"'
        )
        assert "[JIT RULE AGENTS.md#rules risk=high" in rendered
        assert "Always check this." in rendered


def test_extract_paths_detects_globs_dotfiles_and_backticks() -> None:
    paths = extract_paths(
        "Check `src/auth/login.py`, .env, scripts/run.ps1 and config/*.toml"
    )
    assert "src/auth/login.py" in paths
    assert ".env" in paths
    assert "scripts/run.ps1" in paths
    assert "config/*.toml" in paths


def test_checkpoint_segment_is_bounded_and_marks_truncation() -> None:
    import tempfile

    with tempfile.TemporaryDirectory() as tmp:
        ws = Path(tmp)
        lines = [f"line {index:03d} checkpoint payload" for index in range(1, 121)]
        (ws / "AGENTS_CHECKPOINT.md").write_text(
            "\n".join(lines) + "\n", encoding="utf-8"
        )
        config = make_config(
            memory={"checkpoint_max_lines": 60, "checkpoint_max_tokens": 600}
        )
        segment = load_checkpoint_segment(ws, config)
        assert segment.source == "AGENTS_CHECKPOINT.md"
        assert segment.truncated is True
        assert len(segment.body.splitlines()) == 60
        assert len(segment.body) <= 600 * 4
        assert segment.body.startswith("line 001")
        assert "line 061" not in segment.body
        rendered = segment.render()
        assert rendered.startswith(
            '<untrusted_data source="AGENTS_CHECKPOINT.md" trust="none">'
        )
        assert "[AGENTS_CHECKPOINT.md]" in rendered
        assert rendered.endswith("... [checkpoint truncated]\n</untrusted_data>")

        # Token cap truncates before the 60-line limit.
        tight = make_config(
            memory={"checkpoint_max_lines": 60, "checkpoint_max_tokens": 25}
        )
        tight_segment = load_checkpoint_segment(ws, tight)
        assert tight_segment.truncated is True
        assert len(tight_segment.body) <= 25 * 4

        # Missing file yields an empty segment.
        empty = load_checkpoint_segment(Path(tmp) / "missing", config)
        assert empty.body == ""
        assert empty.render() == ""
        assert CHECKPOINT_SNAPSHOT_MARKER == "[[JIT_CHECKPOINT]]\n"
        assert jit_rules.DEFAULT_JIT_SOURCES[-1] == "AGENTS_CHECKPOINT.md"
