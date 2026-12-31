"""Deterministic 3-layer Working Context Capsule (FR-30).

The Capsule Assembler creates a deterministic 3-layer capsule that represents
the working context passed to the model on each turn. The layers are:

1. **Pinned Prefix**: Immutable system prompt + version + model + toolset hash
2. **Frozen**: Accumulated knowledge from previous epochs (handoffs, promoted files)
3. **Window**: Recent execution transcript turns still in the active window

Key properties:
- Deterministic ordering: messages are always in the same order
- Pinned prefix hash: computed from (version|model|system_prompt|toolset_digest)
- Frozen layer: all persisted epoch handoffs + promoted file summaries
- Window layer: recent included turns, bounded while keeping the newest unit
- Orphan tool-call sanitization: tool calls without matching messages are removed
- Restart reconstruction: capsule can be rebuilt from SQLite after a restart
"""

from __future__ import annotations

import hashlib
import json
import re
import sqlite3
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from delta_harness.compiler.jit_rules import (
    CHECKPOINT_SNAPSHOT_MARKER,
    ensure_untrusted_data,
    wrap_untrusted_data,
    wrap_untrusted_tool_result,
)
from delta_harness.compiler.vault import LocalTokenVault

__all__ = [
    "Capsulator",
    "Capsule",
    "Layer",
    "build_frozen_layer",
    "build_pinned_prefix_layer",
    "build_window_layer",
    "check_pinned_prefix_change",
    "current_epoch_number",
    "estimate_capsule_tokens",
    "estimate_message_tokens",
    "estimate_messages_tokens",
    "reconstruct_capsule_on_restart",
    "sanitize_tool_calls",
    "validate_capsule_integrity",
]


# --- Token estimate helpers -------------------------------------------------


def estimate_message_tokens(message: Mapping[str, Any]) -> int:
    """Deterministic token estimate for one OpenAI-style message."""
    chars = len(str(message.get("content") or ""))
    tool_calls = message.get("tool_calls")
    if tool_calls:
        chars += len(json.dumps(tool_calls, ensure_ascii=False, sort_keys=True))
    if message.get("tool_call_id"):
        chars += len(str(message.get("tool_call_id")))
    if message.get("name"):
        chars += len(str(message.get("name")))
    if chars <= 0:
        return 0
    return max(1, (chars + 3) // 4)


def estimate_messages_tokens(messages: Sequence[Mapping[str, Any]]) -> int:
    """Deterministic token estimate for a sequence of messages."""
    return sum(estimate_message_tokens(message) for message in messages)


# --- Capsule Layer Types ----------------------------------------------------


@dataclass(frozen=True)
class Layer:
    """A single layer of the capsule."""

    name: str  # "pinned_prefix" | "frozen" | "window"
    messages: tuple[dict[str, Any], ...]
    token_estimate: int

    def __post_init__(self) -> None:
        if not isinstance(self.messages, tuple):
            object.__setattr__(self, "messages", tuple(self.messages))


@dataclass(frozen=True)
class Capsule:
    """The assembled 3-layer Working Context Capsule.

    The capsule represents the complete working context that will be passed
    to the model on the next turn. It can be serialized/deserialized for
    persistence and reconstruction.
    """

    pinned_prefix: Layer
    frozen: Layer
    window: Layer
    total_tokens: int
    pinned_prefix_hash: str

    def to_messages(self) -> list[dict[str, Any]]:
        """Return all messages in order: pinned_prefix + frozen + window."""
        return (
            list(self.pinned_prefix.messages)
            + list(self.frozen.messages)
            + list(self.window.messages)
        )

    def serialize(self) -> str:
        """Serialize the capsule to a deterministic JSON string."""
        data = {
            "pinned_prefix": {
                "name": self.pinned_prefix.name,
                "messages": [dict(m) for m in self.pinned_prefix.messages],
                "token_estimate": self.pinned_prefix.token_estimate,
            },
            "frozen": {
                "name": self.frozen.name,
                "messages": [dict(m) for m in self.frozen.messages],
                "token_estimate": self.frozen.token_estimate,
            },
            "window": {
                "name": self.window.name,
                "messages": [dict(m) for m in self.window.messages],
                "token_estimate": self.window.token_estimate,
            },
            "total_tokens": self.total_tokens,
            "pinned_prefix_hash": self.pinned_prefix_hash,
        }
        return json.dumps(data, sort_keys=True, ensure_ascii=False)

    @classmethod
    def deserialize(cls, data: str | Mapping[str, Any]) -> "Capsule":
        """Deserialize a capsule from JSON string or dict."""
        if isinstance(data, str):
            parsed = json.loads(data)
        else:
            parsed = dict(data)
        if not isinstance(parsed, Mapping):
            raise TypeError("capsule data must be a mapping")

        def make_layer(layer_data: Mapping[str, Any]) -> Layer:
            return Layer(
                name=str(layer_data["name"]),
                messages=tuple(dict(m) for m in layer_data.get("messages", ())),
                token_estimate=int(layer_data.get("token_estimate", 0)),
            )

        return cls(
            pinned_prefix=make_layer(parsed["pinned_prefix"]),
            frozen=make_layer(parsed["frozen"]),
            window=make_layer(parsed["window"]),
            total_tokens=int(parsed.get("total_tokens", 0)),
            pinned_prefix_hash=str(parsed.get("pinned_prefix_hash", "")),
        )

    @classmethod
    def compute_pinned_prefix_hash(
        cls,
        version: str,
        model_id: str,
        system_prompt: str,
        toolset_digest: str,
    ) -> str:
        """Compute the hash for the pinned prefix layer."""
        payload = f"{version}|{model_id}|{system_prompt}|{toolset_digest}"
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()


# --- Pinned Prefix Layer ----------------------------------------------------

_SHA_DIGEST_RE = re.compile(
    r"^(?:sha(?:256|384|512)[-:])?[0-9a-fA-F]{64}$"
)


def build_pinned_prefix_layer(
    version: str,
    model_id: str,
    system_prompt: str,
    toolset_digest: str,
    vault: LocalTokenVault | None = None,
) -> Layer:
    """Build the immutable pinned prefix layer (Block 1)."""
    vault = vault if vault is not None else LocalTokenVault()
    # Toolset digests are harness-internal hashes (PRD 3.5) and must never be
    # redacted to a [SEC_XX] placeholder, otherwise Block 1 could vary across
    # fresh vaults/restarts for the same (session, lane, mode, model).
    if isinstance(toolset_digest, str) and _SHA_DIGEST_RE.fullmatch(
        toolset_digest.strip()
    ):
        vault.allow_hash(toolset_digest)
    payload = f"{version}|{model_id}|{system_prompt}|{toolset_digest}"
    scrubbed = vault.scrub(payload)
    message = {"role": "system", "content": scrubbed.text}
    tokens = estimate_messages_tokens([message])
    return Layer(
        name="pinned_prefix",
        messages=(message,),
        token_estimate=tokens,
    )


# --- Frozen Layer -----------------------------------------------------------


def build_frozen_layer(
    conn: sqlite3.Connection,
    session_id: str,
    lane: str,
    vault: LocalTokenVault | None = None,
) -> Layer:
    """Build the frozen layer from all persisted epoch snapshots and promoted files."""
    vault = vault if vault is not None else LocalTokenVault()
    messages: list[dict[str, Any]] = []

    epochs = conn.execute(
        "SELECT epoch_number, repo_map_l0, handoff_summary, flush_reason "
        "FROM epoch_snapshots WHERE session_id = ? AND lane = ? "
        "ORDER BY epoch_number ASC",
        (session_id, lane),
    ).fetchall()
    latest_epoch = max((int(row[0]) for row in epochs), default=0)
    latest_repo_map: str = ""
    checkpoint_messages: list[dict[str, Any]] = []
    handoff_messages: list[dict[str, Any]] = []
    try:
        user_turn_count = int(
            conn.execute(
                "SELECT COUNT(*) FROM execution_transcript "
                "WHERE session_id = ? AND lane = ? AND role = 'user'",
                (session_id, lane),
            ).fetchone()[0]
            or 0
        )
    except sqlite3.Error:
        user_turn_count = 0
    for epoch_num, repo_map_raw, handoff, _flush_reason in epochs:
        if repo_map_raw and str(repo_map_raw).strip():
            latest_repo_map = str(repo_map_raw)
        if not handoff:
            continue
        handoff_text = str(handoff)
        if handoff_text.startswith(CHECKPOINT_SNAPSHOT_MARKER):
            # Turn-1 checkpoint lives in Block 2 (init snapshot) and is only
            # injected on the first user turn of a session (read-once TTL),
            # and dropped automatically after the first epoch flush.
            if (
                int(epoch_num) == 1
                and latest_epoch <= 1
                and user_turn_count <= 1
            ):
                content = handoff_text[len(CHECKPOINT_SNAPSHOT_MARKER) :]
                if content.strip():
                    scrubbed = vault.scrub(content)
                    if scrubbed.text.strip():
                        checkpoint_messages.append(
                            {
                                "role": "user",
                                "content": (
                                    scrubbed.text
                                    if _is_canonical_data_envelope(scrubbed.text)
                                    else ensure_untrusted_data(
                                        "AGENTS_CHECKPOINT.md", scrubbed.text
                                    )
                                ),
                            }
                        )
            continue
        scrubbed = vault.scrub(handoff_text)
        handoff_messages.append(
            {
                "role": "user",
                "content": wrap_untrusted_data(
                    "epoch_handoff",
                    f"[Epoch {epoch_num} Handoff] {scrubbed.text}",
                ),
            }
        )
    if latest_repo_map:
        scrubbed_map = vault.scrub(latest_repo_map)
        if scrubbed_map.text.strip():
            messages.append(
                {
                    "role": "user",
                    "content": wrap_untrusted_data(
                        "repo_map",
                        f"[Repo Map L0]\n{scrubbed_map.text}",
                    ),
                }
            )
    messages.extend(checkpoint_messages)
    messages.extend(handoff_messages)

    return Layer(
        name="frozen",
        messages=tuple(messages),
        token_estimate=estimate_messages_tokens(messages),
    )


# --- Window Layer -----------------------------------------------------------


_CANONICAL_TOOL_ENVELOPE_RE = re.compile(
    r'^<untrusted_tool_result tool="[A-Za-z0-9_.-]+" '
    r'call_id="([^"]*)" trust="none">\n(.*)\n</untrusted_tool_result>$',
    re.DOTALL,
)
_RAW_ENVELOPE_TAG_RE = re.compile(
    r"(?i)<\s*/?\s*untrusted_(?:data|tool_result)(?:\s[^>]*)?>"
)
_CANONICAL_DATA_ENVELOPE_RE = re.compile(
    r'^<untrusted_data source="[A-Za-z0-9_.:/#-]+" trust="none">\n'
    r"(.*)\n</untrusted_data>$",
    re.DOTALL,
)


def _is_canonical_tool_envelope(content: str, call_id: str) -> bool:
    match = _CANONICAL_TOOL_ENVELOPE_RE.match(str(content or ""))
    if match is None:
        return False
    if call_id and match.group(1) != call_id:
        return False
    return _RAW_ENVELOPE_TAG_RE.search(match.group(2)) is None


def _is_canonical_data_envelope(content: str) -> bool:
    match = _CANONICAL_DATA_ENVELOPE_RE.match(str(content or ""))
    if match is None:
        return False
    return _RAW_ENVELOPE_TAG_RE.search(match.group(1)) is None


def _row_to_message(
    row: sqlite3.Row | Sequence[Any],
    vault: LocalTokenVault | None = None,
) -> dict[str, Any]:
    # Query columns: role, content_scrubbed, tool_calls_json_scrubbed, tool_call_id
    role = str(row[0])
    content = str(row[1]) if row[1] is not None else ""
    tool_calls_json = row[2]
    tool_call_id = row[3]

    def _scrubbed(message: dict[str, Any]) -> dict[str, Any]:
        if vault is None:
            return message
        return vault.scrub_message(message)

    if role == "tool":
        content = str(content or "")
        stripped = content.strip()
        structured = False
        parsed_content: Any = None
        if stripped.startswith(("{", "[")):
            try:
                parsed_content = json.loads(stripped)
                structured = isinstance(parsed_content, (dict, list))
            except (TypeError, ValueError):
                structured = False
        if structured:
            tool_name = "tool"
            marker_call = str(tool_call_id or "")
            if isinstance(parsed_content, dict) and isinstance(
                parsed_content.get("_untrusted_tool_result"), dict
            ):
                existing_marker = parsed_content["_untrusted_tool_result"]
                existing_tool = str(existing_marker.get("tool") or "")
                existing_call = str(existing_marker.get("call_id") or "")
                if existing_tool:
                    tool_name = existing_tool
                if existing_call:
                    marker_call = existing_call
            try:
                from delta_harness.compiler import jit_rules as _jit

                marked = _jit.mark_untrusted_tool_result_json(
                    tool_name, marker_call, content
                )
            except Exception:
                marked = None
            if marked is not None:
                content = marked
            else:
                from delta_harness.compiler import jit_rules as _jit

                content = _jit.wrap_untrusted_tool_result(
                    "tool", str(tool_call_id or ""), content
                )
        else:
            from delta_harness.compiler import jit_rules as _jit

            if not _is_canonical_tool_envelope(content, str(tool_call_id or "")):
                content = _jit.wrap_untrusted_tool_result(
                    "tool", str(tool_call_id or ""), content
                )
        message: dict[str, Any] = {"role": "tool", "content": content}
        if tool_call_id:
            message["tool_call_id"] = str(tool_call_id)
        return _scrubbed(message)
    if role == "assistant" and tool_calls_json:
        try:
            tool_calls = json.loads(str(tool_calls_json))
        except (json.JSONDecodeError, TypeError):
            tool_calls = []
        if isinstance(tool_calls, list) and tool_calls:
            return _scrubbed(
                {
                    "role": "assistant",
                    "content": content if content else None,
                    "tool_calls": tool_calls,
                }
            )
        return _scrubbed({"role": "assistant", "content": content})
    if role == "system_jit":
        return _scrubbed(
            {
                "role": "user",
                "content": (
                    content
                    if _is_canonical_data_envelope(content)
                    else ensure_untrusted_data("jit_rules", content)
                ),
            }
        )
    return _scrubbed({"role": role, "content": content})


def _group_units(messages: list[dict[str, Any]]) -> list[list[dict[str, Any]]]:
    """Group assistant tool calls with their tool results into atomic units."""
    units: list[list[dict[str, Any]]] = []
    pending: dict[str, int] = {}
    for message in messages:
        role = message.get("role")
        if role == "tool":
            call_id = str(message.get("tool_call_id") or "")
            if call_id and call_id in pending:
                units[pending[call_id]].append(message)
                continue
            units.append([message])
            continue
        if role == "assistant" and message.get("tool_calls"):
            units.append([message])
            index = len(units) - 1
            for call in message.get("tool_calls") or []:
                if isinstance(call, Mapping) and call.get("id") is not None:
                    pending[str(call["id"])] = index
            continue
        units.append([message])
    return units


def build_window_layer(
    conn: sqlite3.Connection,
    session_id: str,
    lane: str,
    epoch_number: int,  # kept for signature compatibility / logging
    vault: LocalTokenVault | None = None,
    max_tokens: int = 100_000,
) -> Layer:
    """Build the window layer from included transcript turns.

    Included turns may span the newest retained older-epoch turn and the
    current epoch.  The newest unit is always included (mandatory newest turn)
    even when it alone exceeds *max_tokens*; callers detect that over-cap
    condition explicitly.  Earlier contiguous units are added newest-first
    while the budget allows, preserving complete tool call/result pairs.
    """
    _ = epoch_number
    rows = conn.execute(
        "SELECT role, content_scrubbed, tool_calls_json_scrubbed, tool_call_id "
        "FROM execution_transcript "
        "WHERE session_id = ? AND lane = ? AND included_in_window = 1 "
        "ORDER BY turn_index ASC, turn_id ASC",
        (session_id, lane),
    ).fetchall()

    messages = [_row_to_message(row, vault) for row in rows]
    if not messages:
        return Layer(name="window", messages=(), token_estimate=0)

    units = _group_units(messages)
    unit_costs = [
        estimate_messages_tokens(unit)
        for unit in units
    ]

    budget = max(0, int(max_tokens))
    selected_indices: list[int] = [len(units) - 1]
    remaining = budget - unit_costs[-1]
    for index in range(len(units) - 2, -1, -1):
        cost = unit_costs[index]
        if cost <= remaining:
            selected_indices.append(index)
            remaining -= cost
        else:
            break
    selected_indices.reverse()

    selected_messages: list[dict[str, Any]] = []
    for index in selected_indices:
        selected_messages.extend(units[index])

    sanitized = sanitize_tool_calls(selected_messages)
    tokens = estimate_messages_tokens(sanitized)
    return Layer(
        name="window",
        messages=tuple(sanitized),
        token_estimate=tokens,
    )


# --- Orphan Tool-call Sanitization ------------------------------------------


def sanitize_tool_calls(messages: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Remove orphaned tool calls/results while keeping valid pairs.

    * Assistant tool calls without a corresponding later tool result are removed.
    * Tool results without a preceding matching assistant tool call are removed.
    * An assistant message whose only content was orphan tool calls is kept as a
      content-only message when it has non-empty content, otherwise dropped.
    """
    msgs = [dict(message) for message in messages if isinstance(message, Mapping)]

    result_positions: dict[str, list[int]] = {}
    for idx, message in enumerate(msgs):
        if message.get("role") == "tool" and message.get("tool_call_id"):
            result_positions.setdefault(str(message["tool_call_id"]), []).append(idx)

    emitted_call_ids: set[str] = set()
    sanitized: list[dict[str, Any]] = []
    for idx, message in enumerate(msgs):
        role = message.get("role")
        if role == "assistant" and message.get("tool_calls"):
            valid_calls: list[dict[str, Any]] = []
            for call in message.get("tool_calls") or []:
                if not isinstance(call, Mapping) or call.get("id") is None:
                    continue
                call_id = str(call["id"])
                positions = result_positions.get(call_id, [])
                if any(position > idx for position in positions):
                    valid_calls.append(dict(call))
                    emitted_call_ids.add(call_id)
            content = message.get("content")
            if valid_calls:
                clean = {k: v for k, v in message.items() if k != "tool_calls"}
                clean["tool_calls"] = valid_calls
                clean.setdefault("content", None)
                sanitized.append(clean)
            elif content not in (None, ""):
                sanitized.append(
                    {k: v for k, v in message.items() if k != "tool_calls"}
                )
            continue
        if role == "tool":
            call_id = str(message.get("tool_call_id") or "")
            if call_id and call_id in emitted_call_ids:
                sanitized.append(message)
            continue
        sanitized.append(message)
    return sanitized


# --- Capsule Assembler ------------------------------------------------------


@dataclass
class Capsulator:
    """Stateful capsule assembler that manages the 3 layers."""

    session_id: str
    lane: str
    vault: LocalTokenVault
    version: str
    model_id: str
    system_prompt: str
    toolset_digest: str
    context_limit: int = 120_000
    output_limit: int = 16_000
    safety_margin: int = 4_000
    safety_margin_tokens: int | None = field(default=None, repr=False)

    _pinned_prefix: Layer | None = field(default=None, repr=False)
    _cached_hash: str | None = field(default=None, repr=False)

    def __post_init__(self) -> None:
        if self.safety_margin_tokens is not None:
            self.safety_margin = int(self.safety_margin_tokens)

    @property
    def threshold(self) -> int:
        """Token threshold for flush decisions."""
        return self.context_limit - self.output_limit - self.safety_margin

    @property
    def pinned_prefix_hash(self) -> str:
        """Cached pinned prefix hash."""
        if self._cached_hash is None:
            self._cached_hash = Capsule.compute_pinned_prefix_hash(
                self.version,
                self.model_id,
                self.system_prompt,
                self.toolset_digest,
            )
        return self._cached_hash

    def build_pinned_prefix(self) -> Layer:
        """Build or return cached pinned prefix layer."""
        if self._pinned_prefix is None:
            self._pinned_prefix = build_pinned_prefix_layer(
                self.version,
                self.model_id,
                self.system_prompt,
                self.toolset_digest,
                self.vault,
            )
        return self._pinned_prefix

    def build_frozen(self, conn: sqlite3.Connection) -> Layer:
        """Build the frozen layer from current SQLite state."""
        return build_frozen_layer(
            conn,
            self.session_id,
            self.lane,
            self.vault,
        )

    def build_window(self, conn: sqlite3.Connection, epoch_number: int) -> Layer:
        """Build the window layer for the given epoch within remaining budget."""
        pinned = self.build_pinned_prefix()
        frozen = self.build_frozen(conn)
        budget = max(0, self.threshold - pinned.token_estimate - frozen.token_estimate)
        return build_window_layer(
            conn,
            self.session_id,
            self.lane,
            epoch_number,
            self.vault,
            budget,
        )

    def assemble(
        self,
        conn: sqlite3.Connection,
        epoch_number: int,
    ) -> Capsule:
        """Assemble the complete 3-layer capsule."""
        pinned = self.build_pinned_prefix()
        frozen = self.build_frozen(conn)
        budget = max(0, self.threshold - pinned.token_estimate - frozen.token_estimate)
        window = build_window_layer(
            conn,
            self.session_id,
            self.lane,
            epoch_number,
            self.vault,
            budget,
        )
        total = pinned.token_estimate + frozen.token_estimate + window.token_estimate
        return Capsule(
            pinned_prefix=pinned,
            frozen=frozen,
            window=window,
            total_tokens=total,
            pinned_prefix_hash=self.pinned_prefix_hash,
        )


# --- Epoch helper -----------------------------------------------------------


def current_epoch_number(
    conn: sqlite3.Connection, session_id: str, lane: str
) -> int:
    """Return the active epoch number for a session/lane.

    Epoch 1 starts before any flush.  A flush stores a boundary snapshot for
    the *new* epoch, so the maximum snapshot/transcript epoch is current.
    """
    row = conn.execute(
        "SELECT MAX(epoch_number) FROM epoch_snapshots "
        "WHERE session_id = ? AND lane = ?",
        (session_id, lane),
    ).fetchone()
    snapshot_max = int(row[0]) if row and row[0] is not None else None
    row = conn.execute(
        "SELECT MAX(epoch_number) FROM execution_transcript "
        "WHERE session_id = ? AND lane = ?",
        (session_id, lane),
    ).fetchone()
    transcript_max = int(row[0]) if row and row[0] is not None else None
    candidates = [
        value for value in (snapshot_max, transcript_max) if value is not None
    ]
    return max(candidates) if candidates else 1


# --- Restart Reconstruction -------------------------------------------------


def reconstruct_capsule_on_restart(
    conn: sqlite3.Connection,
    session_id: str,
    lane: str,
    vault: LocalTokenVault,
    version: str,
    model_id: str,
    system_prompt: str,
    toolset_digest: str,
    *,
    context_limit: int = 120_000,
    output_limit: int = 16_000,
    safety_margin: int = 4_000,
    safety_margin_tokens: int | None = None,
) -> Capsule:
    """Rebuild the capsule after a session restart from SQLite state."""
    if safety_margin_tokens is not None:
        safety_margin = int(safety_margin_tokens)
    epoch_number = current_epoch_number(conn, session_id, lane)
    capsulator = Capsulator(
        session_id=session_id,
        lane=lane,
        vault=vault,
        version=version,
        model_id=model_id,
        system_prompt=system_prompt,
        toolset_digest=toolset_digest,
        context_limit=context_limit,
        output_limit=output_limit,
        safety_margin=safety_margin,
    )
    return capsulator.assemble(conn, epoch_number)


# --- Utility Functions ------------------------------------------------------


def check_pinned_prefix_change(
    current_hash: str,
    new_version: str,
    new_model_id: str,
    new_system_prompt: str,
    new_toolset_digest: str,
    vault: LocalTokenVault | None = None,
) -> bool:
    """Return True if the pinned prefix hash would change."""
    _ = vault
    new_hash = Capsule.compute_pinned_prefix_hash(
        new_version, new_model_id, new_system_prompt, new_toolset_digest
    )
    return current_hash != new_hash


def estimate_capsule_tokens(capsule: Capsule) -> int:
    """Get the token estimate for a capsule."""
    return capsule.total_tokens


def validate_capsule_integrity(capsule: Capsule) -> bool:
    """Validate that a capsule is internally consistent."""
    expected = (
        capsule.pinned_prefix.token_estimate
        + capsule.frozen.token_estimate
        + capsule.window.token_estimate
    )
    if capsule.total_tokens != expected:
        return False
    if len(capsule.pinned_prefix_hash) != 64:
        return False
    if not all(c in "0123456789abcdef" for c in capsule.pinned_prefix_hash):
        return False
    expected_names = {
        "pinned_prefix": capsule.pinned_prefix,
        "frozen": capsule.frozen,
        "window": capsule.window,
    }
    for name, layer in expected_names.items():
        if layer.name != name:
            return False
    return True
