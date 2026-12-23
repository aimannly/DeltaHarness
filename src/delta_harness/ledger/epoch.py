"""Epoch Flusher: deterministic context-window management (FR-06, FR-30).

Implements the epoch-based flushing mechanism that keeps working context
within the active model's configured threshold:

- Token estimator using the same ~4 chars/token rule as the rest of the code
- Threshold: context_limit - output_limit - safety_margin_tokens
- maybe_flush_epoch: decide whether a flush is needed
- Atomic flush_epoch: snapshot + window cut + file-ledger invalidation
- Over-cap guard: single flush, explicit status/error if still over threshold
- Metadata: ESGL saved token estimate returned for usage telemetry
"""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from delta_harness import __version__
from delta_harness.compiler.vault import LocalTokenVault, ScrubbedText
from delta_harness.ledger import db
from delta_harness.ledger.capsule import (
    Capsule,
    Layer,
    build_frozen_layer,
    build_pinned_prefix_layer,
    build_window_layer,
    current_epoch_number,
    estimate_messages_tokens,
)
from delta_harness.ledger.file_ledger import (
    _invalidate_active_context,
    _parse_ranges,
    estimate_tokens,
)

__all__ = [
    "Capsule",
    "CapsuleLayer",
    "FlushResult",
    "SAFETY_MARGIN_TOKENS",
    "assemble_capsule",
    "estimate_messages_tokens",
    "estimate_tokens",
    "flush_epoch",
    "get_current_epoch",
    "maybe_flush_epoch",
    "record_esgl_metadata",
]

# --- Constants --------------------------------------------------------------

# Config default (harness.config.json: ledger.safety_margin_tokens = 4000).
# With context_limit=120000 and output_limit=16000 this yields the 100000
# token context threshold.
SAFETY_MARGIN_TOKENS = 4_000

# Backwards-compatible alias: older code imported a CapsuleLayer type from here.
CapsuleLayer = Layer

_VALID_FLUSH_REASONS = {
    "init",
    "context_limit",
    "mode_switch",
    "model_swap",
    "manual",
}


# --- Flush result -----------------------------------------------------------


@dataclass(frozen=True)
class FlushResult:
    """Result of an epoch flush operation."""

    success: bool
    status: str  # "ok" | "over_cap" | "no_flush_needed" | "error"
    message: str
    capsule: Capsule | None = None
    esgl_saved_tokens_est: int = 0
    error: str | None = None
    epoch_number: int | None = None


# --- Internal assembly helpers ---------------------------------------------


def _threshold(context_limit: int, output_limit: int, safety_margin: int) -> int:
    return int(context_limit) - int(output_limit) - int(safety_margin)


def _resolve_safety_margin(
    safety_margin: int | None,
    safety_margin_tokens: int | None,
) -> int:
    if safety_margin_tokens is not None:
        return int(safety_margin_tokens)
    if safety_margin is not None:
        return int(safety_margin)
    return SAFETY_MARGIN_TOKENS


def _assemble_full_capsule(
    conn: sqlite3.Connection,
    session_id: str,
    lane: str,
    current_epoch: int,
    vault: LocalTokenVault,
    system_prompt: str,
    active_model_id: str,
    toolset_digest: str,
    version: str,
) -> Capsule:
    """Assemble a capsule without truncating the window (pre-flush estimate)."""
    pinned = build_pinned_prefix_layer(
        version, active_model_id, system_prompt, toolset_digest, vault
    )
    frozen = build_frozen_layer(conn, session_id, lane, vault)
    window = build_window_layer(
        conn,
        session_id,
        lane,
        current_epoch,
        vault,
        10**18,
    )
    total = pinned.token_estimate + frozen.token_estimate + window.token_estimate
    pinned_hash = Capsule.compute_pinned_prefix_hash(
        version, active_model_id, system_prompt, toolset_digest
    )
    return Capsule(
        pinned_prefix=pinned,
        frozen=frozen,
        window=window,
        total_tokens=total,
        pinned_prefix_hash=pinned_hash,
    )


def assemble_capsule(
    conn: sqlite3.Connection,
    session_id: str,
    lane: str,
    current_epoch: int,
    vault: LocalTokenVault,
    system_prompt: str,
    active_model_id: str,
    toolset_digest: str,
    context_limit: int,
    output_limit: int,
    *,
    safety_margin: int | None = None,
    safety_margin_tokens: int | None = None,
    version: str | None = None,
) -> Capsule:
    """Assemble the deterministic 3-layer Working Context Capsule.

    Layers (in order):
    1. pinned_prefix: system prompt + version + model + toolset hash
    2. frozen: epoch handoffs + promoted file summaries
    3. window: included transcript turns bounded by remaining threshold budget

    The mandatory newest window unit is always kept, even if it pushes the
    capsule over threshold (callers report that explicitly as over-cap).
    """
    resolved_version = version if version is not None else __version__
    margin = _resolve_safety_margin(safety_margin, safety_margin_tokens)
    threshold = _threshold(context_limit, output_limit, margin)

    pinned = build_pinned_prefix_layer(
        resolved_version, active_model_id, system_prompt, toolset_digest, vault
    )
    frozen = build_frozen_layer(conn, session_id, lane, vault)
    window_budget = max(
        0, threshold - pinned.token_estimate - frozen.token_estimate
    )
    window = build_window_layer(
        conn,
        session_id,
        lane,
        current_epoch,
        vault,
        window_budget,
    )
    total = pinned.token_estimate + frozen.token_estimate + window.token_estimate
    pinned_hash = Capsule.compute_pinned_prefix_hash(
        resolved_version, active_model_id, system_prompt, toolset_digest
    )
    return Capsule(
        pinned_prefix=pinned,
        frozen=frozen,
        window=window,
        total_tokens=total,
        pinned_prefix_hash=pinned_hash,
    )


def maybe_flush_epoch(
    conn: sqlite3.Connection,
    session_id: str,
    lane: str,
    current_epoch: int,
    vault: LocalTokenVault,
    system_prompt: str,
    active_model_id: str,
    toolset_digest: str,
    context_limit: int,
    output_limit: int,
    *,
    safety_margin: int | None = None,
    safety_margin_tokens: int | None = None,
    version: str | None = None,
    repo_map_l0: Any = None,
) -> FlushResult:
    """Flush when the estimated full context reaches/exceeds the threshold.

    Returns ``no_flush_needed`` below the threshold, otherwise a single
    atomic flush with an explicit ``over_cap`` result if the rebuilt capsule
    still exceeds the threshold.
    """
    resolved_version = version if version is not None else __version__
    margin = _resolve_safety_margin(safety_margin, safety_margin_tokens)
    threshold = _threshold(context_limit, output_limit, margin)
    full_capsule = _assemble_full_capsule(
        conn,
        session_id,
        lane,
        current_epoch,
        vault,
        system_prompt,
        active_model_id,
        toolset_digest,
        resolved_version,
    )
    if full_capsule.total_tokens < threshold:
        return FlushResult(
            success=True,
            status="no_flush_needed",
            message="Capsule within threshold, no flush needed",
            capsule=full_capsule,
            esgl_saved_tokens_est=0,
            epoch_number=current_epoch,
        )
    return flush_epoch(
        conn,
        session_id,
        lane,
        current_epoch,
        vault,
        system_prompt,
        active_model_id,
        toolset_digest,
        context_limit,
        output_limit,
        safety_margin=margin,
        version=resolved_version,
        repo_map_l0=repo_map_l0,
    )


# --- Atomic epoch flush -----------------------------------------------------


def _preserved_turn_ids(
    conn: sqlite3.Connection, session_id: str, lane: str
) -> set[int]:
    """Return transcript turn ids that must stay in the window after a flush.

    The newest turn is mandatory.  If it is a tool result, its assistant
    tool-call message and sibling results for the same call group are kept so
    tool call/result pairs remain valid.
    """
    newest = conn.execute(
        "SELECT turn_id, turn_index, role, tool_call_id "
        "FROM execution_transcript "
        "WHERE session_id = ? AND lane = ? AND role <> 'system_jit' "
        "ORDER BY turn_index DESC, turn_id DESC LIMIT 1",
        (session_id, lane),
    ).fetchone()
    if newest is None:
        return set()
    newest_id = int(newest[0])
    newest_index = int(newest[1])
    preserved: set[int] = {newest_id}
    if str(newest[2]) != "tool" or not newest[3]:
        return preserved
    wanted_id = str(newest[3])
    assistants = conn.execute(
        "SELECT turn_id, turn_index, tool_calls_json_scrubbed "
        "FROM execution_transcript "
        "WHERE session_id = ? AND lane = ? AND role = 'assistant' "
        "AND tool_calls_json_scrubbed IS NOT NULL "
        "AND (turn_index < ? OR (turn_index = ? AND turn_id < ?)) "
        "ORDER BY turn_index DESC, turn_id DESC",
        (session_id, lane, newest_index, newest_index, newest_id),
    ).fetchall()
    for assistant in assistants:
        try:
            calls = json.loads(str(assistant[2]))
        except (json.JSONDecodeError, TypeError):
            continue
        if not isinstance(calls, list):
            continue
        call_ids = {
            str(call["id"])
            for call in calls
            if isinstance(call, Mapping) and call.get("id") is not None
        }
        if wanted_id not in call_ids:
            continue
        preserved.add(int(assistant[0]))
        assistant_index = int(assistant[1])
        siblings = conn.execute(
            "SELECT turn_id, tool_call_id FROM execution_transcript "
            "WHERE session_id = ? AND lane = ? AND role = 'tool' "
            "AND (turn_index > ? OR (turn_index = ? AND turn_id > ?)) "
            "ORDER BY turn_index ASC, turn_id ASC",
            (session_id, lane, assistant_index, assistant_index, int(assistant[0])),
        ).fetchall()
        for sibling in siblings:
            if str(sibling[1]) in call_ids:
                preserved.add(int(sibling[0]))
        break
    return preserved


def _build_handoff_summary(
    conn: sqlite3.Connection, session_id: str, lane: str, current_epoch: int
) -> str:
    parts: list[str] = []
    promo_rows = conn.execute(
        "SELECT fl.file_id, fl.visible_line_ranges, fl.rehydrate_count, "
        "fl.promote_ranges, fb.content_scrubbed "
        "FROM file_ledger fl JOIN file_blobs fb "
        "ON fb.content_sha256 = fl.content_sha256 "
        "AND fb.session_id = fl.session_id "
        "WHERE fl.session_id = ? AND fl.lane = ? AND fl.promote_pending = 1 "
        "ORDER BY fl.file_id ASC",
        (session_id, lane),
    ).fetchall()
    for file_id, ranges, count, promote_ranges, content in promo_rows:
        shown_ranges = str(promote_ranges or ranges or "")
        parts.append(
            f"Promoted: {file_id} ranges={shown_ranges} rehydrates={count}"
        )
        lines = str(content or "").splitlines()
        excerpts: list[str] = []
        for start, end in _parse_ranges(str(promote_ranges or ranges or "")):
            first = max(1, start)
            last = min(len(lines), end)
            if last >= first:
                excerpts.append("\n".join(lines[first - 1 : last]))
        if excerpts:
            parts.append(
                f"[Promoted {file_id} excerpt]\n" + "\n".join(excerpts)
            )
    error_rows = conn.execute(
        "SELECT content_scrubbed FROM execution_transcript "
        "WHERE session_id = ? AND lane = ? AND epoch_number = ? "
        "AND role = 'tool' AND content_scrubbed LIKE '%error%' "
        "ORDER BY turn_index ASC LIMIT 3",
        (session_id, lane, current_epoch),
    ).fetchall()
    for row in error_rows:
        parts.append(f"Error: {str(row[0])[:200]}")
    return "\n".join(parts)


def _resolve_repo_map_for_snapshot(
    conn: sqlite3.Connection,
    session_id: str,
    lane: str,
    raw_repo_map: Any,
    vault: LocalTokenVault,
) -> ScrubbedText | None:
    """Resolve an optional repo map (string, ScrubbedText, or factory)."""
    value = raw_repo_map() if callable(raw_repo_map) else raw_repo_map
    if value is not None:
        if isinstance(value, ScrubbedText):
            scrubbed = value
        else:
            scrubbed = vault.scrub(str(value))
        return scrubbed if scrubbed.text.strip() else None
    row = conn.execute(
        "SELECT repo_map_l0 FROM epoch_snapshots "
        "WHERE session_id = ? AND lane = ? "
        "AND repo_map_l0 IS NOT NULL AND TRIM(repo_map_l0) <> '' "
        "ORDER BY epoch_number DESC LIMIT 1",
        (session_id, lane),
    ).fetchone()
    if row is None or not str(row[0]).strip():
        return None
    return vault.scrub(str(row[0]))


def flush_epoch(
    conn: sqlite3.Connection,
    session_id: str,
    lane: str,
    current_epoch: int,
    vault: LocalTokenVault,
    system_prompt: str,
    active_model_id: str,
    toolset_digest: str,
    context_limit: int,
    output_limit: int,
    *,
    safety_margin: int | None = None,
    safety_margin_tokens: int | None = None,
    version: str | None = None,
    flush_reason: str = "context_limit",
    repo_map_l0: Any = None,
) -> FlushResult:
    """Atomically flush the current epoch and start ``current_epoch + 1``.

    The transaction creates the new epoch snapshot, drops older window turns
    while preserving the mandatory newest unit and its tool-call pair, and
    invalidates active ``[REF:]`` file-ledger visibility for flushed epochs.
    If the rebuilt capsule still exceeds the threshold, the flush is committed
    once and an explicit ``over_cap`` failure is returned; repeated calls do
    not flush again until the marker is cleared.
    """
    resolved_version = version if version is not None else __version__
    margin = _resolve_safety_margin(safety_margin, safety_margin_tokens)
    threshold = _threshold(context_limit, output_limit, margin)
    new_epoch = int(current_epoch) + 1
    reason = flush_reason if flush_reason in _VALID_FLUSH_REASONS else "context_limit"

    try:
        if conn.in_transaction:
            conn.commit()
        conn.execute("BEGIN IMMEDIATE")

        # Over-cap marker: if entering this epoch already produced an over-cap
        # snapshot, report it again without creating yet another epoch.
        existing = conn.execute(
            "SELECT capsule_token_estimate FROM epoch_snapshots "
            "WHERE session_id = ? AND lane = ? AND epoch_number = ?",
            (session_id, lane, current_epoch),
        ).fetchone()
        if existing is not None and int(existing[0] or 0) > threshold:
            # Report the full current context without truncating it; an
            # active over-cap marker means the previous flush could not bring
            # the mandatory newest turn under the threshold.
            capsule = _assemble_full_capsule(
                conn,
                session_id,
                lane,
                current_epoch,
                vault,
                system_prompt,
                active_model_id,
                toolset_digest,
                resolved_version,
            )
            conn.rollback()
            return FlushResult(
                success=False,
                status="over_cap",
                message=(
                    f"Capsule still over threshold after flush: "
                    f"{capsule.total_tokens} > {threshold} tokens. "
                    "No repeated flush performed."
                ),
                capsule=capsule,
                esgl_saved_tokens_est=0,
                error="over_cap_after_flush",
                epoch_number=int(current_epoch),
            )

        before_capsule = _assemble_full_capsule(
            conn,
            session_id,
            lane,
            current_epoch,
            vault,
            system_prompt,
            active_model_id,
            toolset_digest,
            resolved_version,
        )
        before_tokens = before_capsule.total_tokens

        handoff_text = _build_handoff_summary(
            conn, session_id, lane, current_epoch
        )

        session_row = conn.execute(
            "SELECT active_mode FROM sessions WHERE session_id = ?",
            (session_id,),
        ).fetchone()
        mode_at_epoch = str(session_row[0]) if session_row else "coding"
        pinned_prefix_hash = Capsule.compute_pinned_prefix_hash(
            resolved_version, active_model_id, system_prompt, toolset_digest
        )

        db.insert_epoch_snapshot(
            conn,
            session_id=session_id,
            lane=lane,
            epoch_number=new_epoch,
            mode_at_epoch=mode_at_epoch,
            pinned_prefix_hash=pinned_prefix_hash,
            repo_map_l0=_resolve_repo_map_for_snapshot(
                conn, session_id, lane, repo_map_l0, vault
            ),
            handoff_summary=vault.scrub(handoff_text),
            capsule_token_estimate=0,
            flush_reason=reason,
        )
        # Promotions are materialized once in the snapshot that follows the
        # rehydration threshold; clear them so later flushes do not re-embed.
        conn.execute(
            "UPDATE file_ledger SET promote_pending = 0, promote_ranges = '' "
            "WHERE session_id = ? AND lane = ? AND promote_pending = 1",
            (session_id, lane),
        )

        preserved = _preserved_turn_ids(conn, session_id, lane)
        if preserved:
            placeholders = ",".join("?" for _ in preserved)
            ids = sorted(preserved)
            conn.execute(
                f"UPDATE execution_transcript "
                f"SET included_in_window = CASE WHEN turn_id IN ({placeholders}) "
                f"THEN 1 ELSE 0 END "
                f"WHERE session_id = ? AND lane = ?",
                (*ids, session_id, lane),
            )
        else:
            conn.execute(
                "UPDATE execution_transcript SET included_in_window = 0 "
                "WHERE session_id = ? AND lane = ?",
                (session_id, lane),
            )

        # A write_file/replace_text sync from a discarded turn must not leave
        # a dangling [REF:] pointing at content the model can no longer see.
        _invalidate_active_context(
            conn,
            session_id,
            lane=lane,
            up_to_epoch=int(current_epoch),
        )

        new_capsule = assemble_capsule(
            conn,
            session_id,
            lane,
            new_epoch,
            vault,
            system_prompt,
            active_model_id,
            toolset_digest,
            context_limit,
            output_limit,
            safety_margin=margin,
            version=resolved_version,
        )
        conn.execute(
            "UPDATE epoch_snapshots SET capsule_token_estimate = ? "
            "WHERE session_id = ? AND lane = ? AND epoch_number = ?",
            (new_capsule.total_tokens, session_id, lane, new_epoch),
        )
        conn.commit()
    except sqlite3.Error as exc:
        if conn.in_transaction:
            conn.rollback()
        return FlushResult(
            success=False,
            status="error",
            message=f"Database error during epoch flush: {exc}",
            error=str(exc),
        )
    except Exception as exc:
        if conn.in_transaction:
            conn.rollback()
        return FlushResult(
            success=False,
            status="error",
            message=f"Unexpected error during epoch flush: {exc}",
            error=str(exc),
        )

    esgl_saved = max(0, before_tokens - new_capsule.total_tokens)
    if new_capsule.total_tokens > threshold:
        return FlushResult(
            success=False,
            status="over_cap",
            message=(
                f"Capsule still over threshold after flush: "
                f"{new_capsule.total_tokens} > {threshold} tokens. "
                "Manual intervention required (summarize, reduce context, or increase limits)."
            ),
            capsule=new_capsule,
            esgl_saved_tokens_est=esgl_saved,
            error="over_cap_after_flush",
            epoch_number=new_epoch,
        )

    return FlushResult(
        success=True,
        status="ok",
        message=f"Epoch flushed successfully. Saved ~{esgl_saved} tokens (ESGL).",
        capsule=new_capsule,
        esgl_saved_tokens_est=esgl_saved,
        epoch_number=new_epoch,
    )


def get_current_epoch(
    conn: sqlite3.Connection, session_id: str, lane: str = "executor"
) -> int:
    """Return the active epoch number for a session/lane."""
    return current_epoch_number(conn, session_id, lane)


def record_esgl_metadata(
    conn: sqlite3.Connection,
    session_id: str,
    lane: str = "executor",
    epoch_number: int = 1,
    esgl_saved_tokens_est: int = 0,
) -> None:
    """Compatibility no-op: ESGL savings are telemetry, not snapshot tokens.

    ``epoch_snapshots.capsule_token_estimate`` stores the rebuilt capsule size
    used by the over-cap marker.  The saved estimate is recorded on the
    request telemetry row (``llm_usage_events.esgl_saved_tokens_est``).
    """
    _ = (conn, session_id, lane, epoch_number, esgl_saved_tokens_est)
