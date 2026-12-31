"""Tests for the deterministic 3-layer Working Context Capsule (FR-30)."""

from __future__ import annotations

import hashlib
import json
import sqlite3
from pathlib import Path

import pytest

from delta_harness.compiler.jit_rules import CHECKPOINT_SNAPSHOT_MARKER
from delta_harness.compiler.vault import LocalTokenVault
from delta_harness.ledger import capsule, db
from delta_harness.ledger.capsule import (
    Capsulator,
    Capsule,
    build_frozen_layer,
    build_pinned_prefix_layer,
    build_window_layer,
    check_pinned_prefix_change,
    current_epoch_number,
    estimate_capsule_tokens,
    estimate_messages_tokens,
    reconstruct_capsule_on_restart,
    sanitize_tool_calls,
    validate_capsule_integrity,
)

VERSION = "0.4.0"
MODEL = "kenari/test-executor"
PROMPT = "You are DeltaHarness in single-lane executor mode."
TOOLSET = "toolset-digest-abc"


@pytest.fixture
def vault() -> LocalTokenVault:
    return LocalTokenVault(
        include_repo_git_shas=False, include_lockfile_hashes=False
    )


@pytest.fixture
def ledger(tmp_path: Path):
    path = tmp_path / "ledger.db"
    db.init_ledger_db(path)
    conn = db.connect(path)
    db.insert_session(conn, session_id="S-1", pinned_prefix_hash="prefix-hash")
    conn.commit()
    try:
        yield conn
    finally:
        conn.close()


def add_turn(
    conn: sqlite3.Connection,
    vault: LocalTokenVault,
    *,
    index: int,
    role: str,
    content: str = "",
    epoch: int = 1,
    tool_calls: list[dict] | None = None,
    tool_call_id: str | None = None,
    session_id: str = "S-1",
    lane: str = "executor",
) -> None:
    db.insert_execution_transcript(
        conn,
        session_id=session_id,
        epoch_number=epoch,
        turn_index=index,
        role=role,
        content_scrubbed=vault.scrub(content),
        lane=lane,
        token_estimate=len(content) // 4,
        tool_calls_json_scrubbed=(
            vault.scrub(json.dumps(tool_calls, ensure_ascii=False))
            if tool_calls is not None
            else None
        ),
        tool_call_id=tool_call_id,
    )


def make_capsulator(vault: LocalTokenVault, **overrides) -> Capsulator:
    kwargs = dict(
        session_id="S-1",
        lane="executor",
        vault=vault,
        version=VERSION,
        model_id=MODEL,
        system_prompt=PROMPT,
        toolset_digest=TOOLSET,
    )
    kwargs.update(overrides)
    return Capsulator(**kwargs)


# --- Pinned prefix (Block 1) ------------------------------------------------


def test_pinned_prefix_is_deterministic_and_hash_tracks_inputs(vault) -> None:
    layer = build_pinned_prefix_layer(
        VERSION, MODEL, PROMPT, TOOLSET, vault
    )
    assert layer.name == "pinned_prefix"
    assert len(layer.messages) == 1
    assert layer.messages[0]["role"] == "system"
    assert PROMPT in layer.messages[0]["content"]
    assert layer.token_estimate == estimate_messages_tokens(layer.messages)

    h1 = Capsule.compute_pinned_prefix_hash(VERSION, MODEL, PROMPT, TOOLSET)
    h2 = Capsule.compute_pinned_prefix_hash(VERSION, MODEL, PROMPT, TOOLSET)
    assert h1 == h2
    assert len(h1) == 64

    assert Capsule.compute_pinned_prefix_hash(
        "0.2.0", MODEL, PROMPT, TOOLSET
    ) != h1
    assert Capsule.compute_pinned_prefix_hash(
        VERSION, "other/model", PROMPT, TOOLSET
    ) != h1
    assert Capsule.compute_pinned_prefix_hash(
        VERSION, MODEL, "different prompt", TOOLSET
    ) != h1
    assert Capsule.compute_pinned_prefix_hash(
        VERSION, MODEL, PROMPT, "other-toolset"
    ) != h1
    assert check_pinned_prefix_change(h1, VERSION, MODEL, PROMPT, TOOLSET) is False
    assert check_pinned_prefix_change(
        h1, VERSION, "other/model", PROMPT, TOOLSET
    ) is True


def test_pinned_prefix_keeps_harness_sha256_toolset_digest_unredacted() -> None:
    digest = hashlib.sha256(b"locked-tool-schema").hexdigest()
    vault_a = LocalTokenVault(
        include_repo_git_shas=False, include_lockfile_hashes=False
    )
    vault_b = LocalTokenVault(
        include_repo_git_shas=False, include_lockfile_hashes=False
    )
    layer_a = build_pinned_prefix_layer(VERSION, MODEL, PROMPT, digest, vault_a)
    layer_b = build_pinned_prefix_layer(VERSION, MODEL, PROMPT, digest, vault_b)
    assert layer_a == layer_b
    content = layer_a.messages[0]["content"]
    assert digest in content
    assert "[SEC_" not in content
    assert vault_a.is_allowlisted(digest)


def test_capsulator_assembly_is_byte_identical_and_serializable(
    ledger, vault
) -> None:
    add_turn(ledger, vault, index=1, role="user", content="hello")
    add_turn(ledger, vault, index=2, role="assistant", content="hi there")
    ledger.commit()

    capsulator = make_capsulator(vault)
    first = capsulator.assemble(ledger, 1)
    second = capsulator.assemble(ledger, 1)
    assert first.serialize() == second.serialize()
    assert first.pinned_prefix == second.pinned_prefix
    assert first.pinned_prefix_hash == capsulator.pinned_prefix_hash
    assert validate_capsule_integrity(first)
    assert estimate_capsule_tokens(first) == first.total_tokens
    assert [layer.name for layer in (first.pinned_prefix, first.frozen, first.window)] == [
        "pinned_prefix",
        "frozen",
        "window",
    ]
    assert first.to_messages()[0]["role"] == "system"
    assert [m["role"] for m in first.window.messages] == ["user", "assistant"]

    restored = Capsule.deserialize(first.serialize())
    assert restored.serialize() == first.serialize()
    assert restored.to_messages() == first.to_messages()
    assert validate_capsule_integrity(restored)
    assert first.total_tokens == capsulator.threshold or first.total_tokens <= capsulator.threshold


def test_capsulator_threshold_matches_context_math(vault) -> None:
    cap = make_capsulator(
        vault,
        context_limit=120_000,
        output_limit=16_000,
        safety_margin=4_000,
    )
    assert cap.threshold == 100_000
    assert 120_000 - 16_000 - 4_000 == 100_000


# --- Frozen layer -----------------------------------------------------------


def test_frozen_layer_contains_epochs_and_promoted_files(ledger, vault) -> None:
    db.insert_epoch_snapshot(
        ledger,
        session_id="S-1",
        epoch_number=2,
        mode_at_epoch="coding",
        pinned_prefix_hash="hash",
        handoff_summary=vault.scrub(
            "second handoff\n"
            "Promoted: f01 ranges=L1-5 rehydrates=2\n"
            "line 001 content"
        ),
        flush_reason="context_limit",
    )
    db.insert_epoch_snapshot(
        ledger,
        session_id="S-1",
        epoch_number=1,
        mode_at_epoch="coding",
        pinned_prefix_hash="hash",
        handoff_summary=vault.scrub("first handoff"),
        flush_reason="init",
    )

    for file_id, count in (("f01", 2), ("f02", 1)):
        db.insert_file_registry(
            ledger,
            session_id="S-1",
            file_id=file_id,
            canonical_path=vault.scrub(f"src/{file_id}.py"),
        )
        db.insert_file_blob(
            ledger,
            session_id="S-1",
            content_sha256=(file_id * 32)[:64],
            content_scrubbed=vault.scrub(f"content {file_id}"),
        )
        db.insert_file_ledger(
            ledger,
            session_id="S-1",
            file_id=file_id,
            content_sha256=(file_id * 32)[:64],
            zoom_level="L3",
            visible_line_ranges="L1-5",
            lane="executor",
            in_active_context=1,
            rehydrate_count=count,
            last_seen_epoch=2,
        )
    ledger.commit()

    frozen = build_frozen_layer(ledger, "S-1", "executor", vault)
    contents = [message["content"] for message in frozen.messages]
    assert len(contents) == 2
    assert '<untrusted_data source="epoch_handoff"' in contents[0]
    assert "[Epoch 1 Handoff] first handoff" in contents[0]
    assert '<untrusted_data source="epoch_handoff"' in contents[1]
    assert (
        "[Epoch 2 Handoff] second handoff\n"
        "Promoted: f01 ranges=L1-5 rehydrates=2\n"
        "line 001 content"
    ) in contents[1]
    assert frozen.token_estimate == estimate_messages_tokens(frozen.messages)
    assert all(message["role"] == "user" for message in frozen.messages)


# --- Window layer and sanitization -----------------------------------------


def test_window_keeps_newest_unit_even_over_budget(ledger, vault) -> None:
    add_turn(ledger, vault, index=1, role="user", content="old message " + "a" * 200)
    add_turn(ledger, vault, index=2, role="assistant", content="old reply")
    add_turn(ledger, vault, index=3, role="user", content="newest")
    ledger.commit()

    layer = build_window_layer(
        ledger, "S-1", "executor", 1, vault, max_tokens=0
    )
    assert [m["content"] for m in layer.messages] == ["newest"]
    assert layer.token_estimate == estimate_messages_tokens(layer.messages)


def test_window_keeps_tool_call_and_result_pair_atomic(ledger, vault) -> None:
    add_turn(ledger, vault, index=1, role="user", content="old " + "o" * 400)
    calls = [
        {
            "id": "call-1",
            "type": "function",
            "function": {"name": "read_file", "arguments": "{}"},
        }
    ]
    add_turn(
        ledger,
        vault,
        index=2,
        role="assistant",
        tool_calls=calls,
        content="",
    )
    add_turn(
        ledger,
        vault,
        index=3,
        role="tool",
        content="result",
        tool_call_id="call-1",
    )
    ledger.commit()

    # Budget only large enough for the newest unit (assistant + tool result).
    unit_cost = estimate_messages_tokens(
        [
            {"role": "assistant", "content": None, "tool_calls": calls},
            {"role": "tool", "content": "result", "tool_call_id": "call-1"},
        ]
    )
    layer = build_window_layer(
        ledger, "S-1", "executor", 1, vault, max_tokens=unit_cost
    )
    assert [m["role"] for m in layer.messages] == ["assistant", "tool"]
    assert layer.messages[0]["tool_calls"][0]["id"] == "call-1"
    assert layer.messages[1]["tool_call_id"] == "call-1"
    assert all(m["role"] != "user" for m in layer.messages)


def test_sanitize_tool_calls_removes_orphans_and_keeps_valid_pairs() -> None:
    messages = [
        {"role": "user", "content": "hi"},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "orphan-call",
                    "type": "function",
                    "function": {"name": "shell", "arguments": "{}"},
                }
            ],
        },
        {
            "role": "assistant",
            "content": "thinking",
            "tool_calls": [
                {
                    "id": "orphan-with-content",
                    "type": "function",
                    "function": {"name": "shell", "arguments": "{}"},
                }
            ],
        },
        {"role": "tool", "content": "orphan result", "tool_call_id": "missing"},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "valid-call",
                    "type": "function",
                    "function": {"name": "read_file", "arguments": "{}"},
                }
            ],
        },
        {"role": "tool", "content": "valid result", "tool_call_id": "valid-call"},
    ]

    sanitized = sanitize_tool_calls(messages)
    assert [m["role"] for m in sanitized] == [
        "user",
        "assistant",
        "assistant",
        "tool",
    ]
    assert sanitized[1] == {"role": "assistant", "content": "thinking"}
    assert sanitized[2]["tool_calls"][0]["id"] == "valid-call"
    assert sanitized[3]["tool_call_id"] == "valid-call"
    assert all(m.get("content") != "orphan result" for m in sanitized)


# --- Restart reconstruction -------------------------------------------------


def test_restart_reconstruction_is_identical_including_tool_pairs(
    ledger, vault
) -> None:
    add_turn(ledger, vault, index=1, role="user", content="find the file")
    calls = [
        {
            "id": "call-9",
            "type": "function",
            "function": {"name": "read_file", "arguments": '{"path": "a.py"}'},
        }
    ]
    add_turn(
        ledger,
        vault,
        index=2,
        role="assistant",
        content="",
        tool_calls=calls,
    )
    add_turn(
        ledger,
        vault,
        index=3,
        role="tool",
        content="file body",
        tool_call_id="call-9",
    )
    add_turn(ledger, vault, index=4, role="assistant", content="done")
    db.insert_epoch_snapshot(
        ledger,
        session_id="S-1",
        epoch_number=2,
        mode_at_epoch="coding",
        pinned_prefix_hash="hash",
        handoff_summary=vault.scrub("handoff note"),
        flush_reason="context_limit",
    )
    ledger.commit()
    assert current_epoch_number(ledger, "S-1", "executor") == 2

    before = make_capsulator(vault).assemble(ledger, 2)
    before_json = before.serialize()

    fresh_vault = LocalTokenVault(
        include_repo_git_shas=False, include_lockfile_hashes=False
    )
    after = reconstruct_capsule_on_restart(
        ledger,
        "S-1",
        "executor",
        fresh_vault,
        VERSION,
        MODEL,
        PROMPT,
        TOOLSET,
    )
    assert after.serialize() == before_json
    assert after.to_messages() == before.to_messages()
    assert after.pinned_prefix_hash == before.pinned_prefix_hash

    assistant_calls = [
        m for m in after.window.messages if m.get("role") == "assistant" and m.get("tool_calls")
    ]
    tool_results = [m for m in after.window.messages if m.get("role") == "tool"]
    assert len(assistant_calls) == 1
    assert len(tool_results) == 1
    assert assistant_calls[0]["tool_calls"][0]["id"] == "call-9"
    assert tool_results[0]["tool_call_id"] == "call-9"


def test_frozen_layer_checkpoint_block2_and_repo_map_lifecycle(ledger, vault) -> None:
    db.insert_epoch_snapshot(
        ledger,
        session_id="S-1",
        epoch_number=1,
        mode_at_epoch="coding",
        pinned_prefix_hash="hash",
        repo_map_l0=vault.scrub("REPO_MAP_L0\nsrc/app.py: def app()"),
        handoff_summary=vault.scrub(
            CHECKPOINT_SNAPSHOT_MARKER
            + "[AGENTS_CHECKPOINT.md]\nNEXT_STEP: continue phase 3"
        ),
        flush_reason="init",
    )
    ledger.commit()
    frozen = build_frozen_layer(ledger, "S-1", "executor", vault)
    contents = [m["content"] for m in frozen.messages]
    assert len(contents) == 2
    assert '<untrusted_data source="repo_map"' in contents[0]
    assert "[Repo Map L0]\nREPO_MAP_L0\nsrc/app.py: def app()" in contents[0]
    assert '<untrusted_data source="AGENTS_CHECKPOINT.md"' in contents[1]
    assert "[AGENTS_CHECKPOINT.md]\nNEXT_STEP: continue phase 3" in contents[1]
    assert all("[[JIT_CHECKPOINT]]" not in c for c in contents)
    assert frozen.token_estimate == estimate_messages_tokens(frozen.messages)

    db.insert_epoch_snapshot(
        ledger,
        session_id="S-1",
        epoch_number=2,
        mode_at_epoch="coding",
        pinned_prefix_hash="hash",
        handoff_summary=vault.scrub("flushed handoff"),
        flush_reason="context_limit",
    )
    ledger.commit()
    frozen_after = build_frozen_layer(ledger, "S-1", "executor", vault)
    contents_after = [m["content"] for m in frozen_after.messages]
    # Repo map falls back to the latest persisted snapshot; the checkpoint is
    # dropped once the session has flushed to epoch 2.
    assert any(
        '<untrusted_data source="repo_map"' in c
        and "[Repo Map L0]\nREPO_MAP_L0\nsrc/app.py: def app()" in c
        for c in contents_after
    )
    assert not any("NEXT_STEP" in c for c in contents_after)
    assert any("[Epoch 2 Handoff] flushed handoff" in c for c in contents_after)


def test_estimate_message_tokens_handles_tool_calls_and_empty() -> None:
    assert capsule.estimate_message_tokens({"role": "user", "content": ""}) == 0
    plain = capsule.estimate_message_tokens({"role": "user", "content": "abcd"})
    assert plain == 1
    with_calls = capsule.estimate_message_tokens(
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "c1",
                    "type": "function",
                    "function": {"name": "shell", "arguments": "{}"},
                }
            ],
        }
    )
    assert with_calls > 1
    assert estimate_messages_tokens([{"role": "user", "content": "hi"}]) >= 1
