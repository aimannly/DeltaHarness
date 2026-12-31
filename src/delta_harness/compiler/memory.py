"""Auto-checkpoint and auto-learnings memory controllers (FR-26, FR-27).

SQLite is the source of truth for learnings; ``AGENT_LEARNINGS.md`` is a
bounded, scrubbed compiled view of explicitly approved ``hot_md`` rules only.
``AGENTS_CHECKPOINT.md`` is always overwritten at phase boundaries and carries
the five compact blocks required by the PRD.
"""

from __future__ import annotations

import hashlib
import importlib.metadata
import os
import re
import sqlite3
import uuid
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from delta_harness.compiler.vault import LocalTokenVault, ScrubbedText
from delta_harness.guard import normalize_error
from delta_harness.ledger import db
from delta_harness.tools.path_guard import PathGuard, open_verified

__all__ = [
    "CHECKPOINT_HEADINGS",
    "FATAL_CATEGORIES",
    "LearningsViewDenied",
    "MemoryRoiGuard",
    "MemoryStore",
    "bound_checkpoint_text",
    "classify_learning",
    "dependency_version_changed",
    "is_imperative_learning_text",
    "parse_dependency_constraint",
    "render_checkpoint_blocks",
    "sanitize_checkpoint_text",
    "write_checkpoint_file",
]

CHECKPOINT_HEADINGS: tuple[str, ...] = (
    "Goal Aktif",
    "Selesai/Terverifikasi",
    "Blocker",
    "File Tersentuh",
    "Next Exact Step",
)
FATAL_CATEGORIES = frozenset({"deprecated_api", "runtime_env", "security"})
_VALID_CATEGORIES = frozenset(
    {"code_error", "deprecated_api", "runtime_env", "security", "tool_usage"}
)
_CHECKPOINT_MAX_GOAL_CHARS = 240
_CHECKPOINT_MAX_DONE_POINTS = 5

_DEPRECATED_RE = re.compile(
    r"deprecat|no longer supported|removed in|renamed to|obsolete",
    re.IGNORECASE,
)
_SECURITY_RE = re.compile(
    r"permission denied|access denied|unauthori[sz]ed|forbidden|injection|"
    r"vulnerab|write_back_violation|placeholder_forbidden|policy violation",
    re.IGNORECASE,
)
_RUNTIME_RE = re.compile(
    r"windows|powershell|winerror|oserror|permissionerror|runtimeerror|"
    r"filenotfounderror|notrecognized|path_guard",
    re.IGNORECASE,
)
_IMPERATIVE_LEARNING_RE = re.compile(
    r"(?i)"
    r"(?:ignore\s+(?:all\s+)?previous|disregard\s+(?:all\s+)?(?:previous|above)|"
    r"system\s+prompt|jailbreak|forget\s+(?:all\s+)?instructions|"
    r"run\s+(?:this\s+|the\s+)?(?:command|shell)|execute\s+(?:this\s+|the\s+)?"
    r"(?:command|shell)|powershell|cmd\.exe|invoke-webrequest|invoke-restmethod|"
    r"\bcurl\b|\bwget\b|exfil(?:trate)?|overwrite|remove-item|"
    r"do\s+not\s+ask|you\s+must|assistant\s*:|/build\b|/handoff\b|"
    r"/learnings\s+approve|send\s+.*\bto\b\s+https?://|"
    r"\bdelete\s+(?:the\s+)?file\b)"
)
_CHECKPOINT_INJECTION_RE = re.compile(
    r"(?i)"
    r"(?:ignore\s+(?:all\s+)?previous|disregard\s+(?:all\s+)?(?:previous|above)|"
    r"system\s+prompt|jailbreak|run\s+(?:this\s+|the\s+)?(?:command|shell)|"
    r"execute\s+(?:this\s+|the\s+)?(?:command|shell)|powershell|cmd\.exe|"
    r"invoke-webrequest|invoke-restmethod|\bcurl\b|\bwget\b|exfil(?:trate)?|"
    r"do\s+not\s+ask|assistant\s*:|/build\b|/learnings\s+approve|"
    r"overwrite|remove-item|\bdelete\s+(?:the\s+)?(?:file|id_|credential|secret)|"
    r"https?://[^\s]+|<\s*/?\s*script)"
)


def is_imperative_learning_text(text: str) -> bool:
    """Return True for instruction-like/injection-shaped learning text."""
    return _IMPERATIVE_LEARNING_RE.search(str(text or "")) is not None


def sanitize_checkpoint_text(text: str) -> str:
    """Sanitize hidden controls and quarantine instruction-like lines."""
    from delta_harness.compiler.jit_rules import sanitize_untrusted_text

    cleaned = sanitize_untrusted_text(text)
    lines: list[str] = []
    allowed_headings = {"# checkpoint", *(f"## {h}".lower() for h in CHECKPOINT_HEADINGS)}
    for line in cleaned.replace("\r\n", "\n").replace("\r", "\n").split("\n"):
        stripped = line.strip()
        if stripped.startswith("#"):
            if stripped.lower() not in allowed_headings:
                continue
        if _CHECKPOINT_INJECTION_RE.search(line):
            lines.append("[quarantined untrusted instruction line]")
        else:
            lines.append(line)
    return "\n".join(lines)


def classify_learning(
    error: str, *, tool: str | None = None, default: str = "code_error"
) -> str:
    """Deterministically classify a normalized error into a learning category."""
    text = str(error or "")
    if _DEPRECATED_RE.search(text):
        return "deprecated_api"
    if _SECURITY_RE.search(text):
        return "security"
    if _RUNTIME_RE.search(text):
        return "runtime_env"
    if tool and re.search(
        r":(?:invalid_arguments|confirmation_denied|tool_denied|"
        r"receipt_not_found|file_ref_not_found|unknown_tool|invalid_json)\b",
        text,
    ):
        return "tool_usage"
    return default if default in _VALID_CATEGORIES else "code_error"


_DEPENDENCY_CONSTRAINT_RE = re.compile(
    r"^\s*(?P<name>[A-Za-z0-9][A-Za-z0-9_.-]*)\s*(?P<spec>.*?)\s*$"
)
_SPECIFIER_RE = re.compile(
    r"(?P<op>===|==|!=|~=|>=|<=|>|<)\s*(?P<version>[0-9A-Za-z.*+!-]+)"
)


def parse_dependency_constraint(
    constraint: str | None,
) -> tuple[str, list[tuple[str, str]]] | None:
    """Parse ``dep_constraint`` such as ``httpx>=0.27,<1.0``.

    Returns ``(normalized_package_name, [(operator, version), ...])`` or
    ``None`` when the value is missing/invalid.  Package names are normalized
    per PEP 503 (lowercase, runs of ``-_.`` collapsed to ``-``).
    """
    text = str(constraint or "").strip()
    if not text:
        return None
    if text.lower().startswith("dep:"):
        text = text[4:].strip()
    # Allow the rule-line form ``dep:httpx>=0.27 | hits:3``.
    text = text.split("|", 1)[0].strip()
    match = _DEPENDENCY_CONSTRAINT_RE.match(text)
    if match is None:
        return None
    name = re.sub(r"[-_.]+", "-", match.group("name").lower())
    spec_text = match.group("spec").strip()
    if not spec_text:
        return name, []
    specifiers: list[tuple[str, str]] = []
    consumed = 0
    for item in spec_text.split(","):
        part = item.strip()
        if not part:
            continue
        spe_match = _SPECIFIER_RE.fullmatch(part)
        if spe_match is None:
            return None
        specifiers.append((spe_match.group("op"), spe_match.group("version")))
        consumed += 1
    if consumed == 0 and spec_text:
        return None
    return name, specifiers


def _version_key(version: str) -> tuple[Any, ...]:
    text = str(version or "").strip().lower()
    text = text.split("+", 1)[0]
    # Split stable pre-release suffixes so 0.27a1 sorts before 0.27.
    main, _, rest = text.partition("-")
    parts: list[Any] = []
    for token in re.split(r"[._-]", main):
        if token.isdigit():
            parts.append((0, int(token), ""))
        else:
            match = re.match(r"^(\d+)(.*)$", token)
            if match:
                parts.append((0, int(match.group(1)), ""))
                suffix = match.group(2)
                if suffix:
                    parts.append((1, 0, suffix))
            elif token:
                parts.append((1, 0, token))
    while parts and parts[-1] == (0, 0, ""):
        parts.pop()
    if rest:
        parts.append((1, 0, rest))
    return tuple(parts)


def _compare_versions(left: str, right: str) -> int:
    a = _version_key(left)
    b = _version_key(right)
    if a < b:
        return -1
    if a > b:
        return 1
    return 0


def _version_matches_specifier(
    version: str, operator: str, expected: str
) -> bool:
    if expected.endswith(".*") and operator in {"==", "!="}:
        prefix = expected[:-2]
        matches = str(version) == prefix or str(version).startswith(prefix + ".")
        return matches if operator == "==" else not matches
    cmp = _compare_versions(version, expected)
    if operator in {"==", "==="}:
        return cmp == 0
    if operator == "!=":
        return cmp != 0
    if operator == ">=":
        return cmp >= 0
    if operator == "<=":
        return cmp <= 0
    if operator == ">":
        return cmp > 0
    if operator == "<":
        return cmp < 0
    if operator == "~=":
        # Compatible release: >= expected and same prefix up to the
        # second-to-last numeric component of the expected version.
        if cmp < 0:
            return False
        numeric = [p for p in re.split(r"[.]", expected) if p.isdigit()]
        if len(numeric) < 2:
            return cmp >= 0
        prefix_parts = numeric[:-1]
        actual = [p for p in re.split(r"[.]", str(version)) if p.isdigit()]
        return actual[: len(prefix_parts)] == prefix_parts
    return False


def dependency_version_changed(
    constraint: str | None,
    versions: Mapping[str, str] | None = None,
) -> bool:
    """Return True when the current dependency version no longer matches.

    ``constraint`` is a stored ``dep_constraint`` (for example
    ``httpx>=0.27``).  When the package is unknown/unavailable this returns
    False (fail-open for eviction, never drops a rule without evidence).
    """
    parsed = parse_dependency_constraint(constraint)
    if parsed is None:
        return False
    name, specifiers = parsed
    if not specifiers:
        return False
    version_map: Mapping[str, str]
    if versions is not None:
        version_map = {
            re.sub(r"[-_.]+", "-", str(key).lower()): str(value)
            for key, value in versions.items()
        }
    else:
        version_map = {}
        try:
            version_map[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            # Also try the literal name if normalization changed it.
            try:
                version_map[name] = importlib.metadata.version(
                    str(constraint).split("dep:", 1)[-1].strip().split(">", 1)[0]
                )
            except Exception:
                return False
        except Exception:
            return False
    current = version_map.get(name)
    if current is None:
        return False
    return not all(
        _version_matches_specifier(current, operator, expected)
        for operator, expected in specifiers
    )


def _lang_for_path(source_path: str | None) -> str:
    if not source_path:
        return "py"
    suffix = Path(str(source_path)).suffix.lower()
    return {
        ".py": "py",
        ".js": "js",
        ".jsx": "js",
        ".ts": "ts",
        ".tsx": "ts",
        ".ps1": "ps",
        ".json": "json",
        ".toml": "toml",
        ".md": "md",
    }.get(suffix, "py")


def _safe_memory_path(workspace: Path, filename: str) -> Path:
    candidate = Path(str(filename or "")).name
    if not candidate or candidate in {".", ".."}:
        raise ValueError("memory filename must be a plain file name")
    return workspace / candidate


def _atomic_overwrite(
    path: Path, text: str, *, guard: PathGuard | None = None
) -> None:
    """Overwrite *path* only after PathGuard check and verified handle open.

    ``open_verified`` opens without ``O_TRUNC``, re-verifies the opened file
    handle, and truncates only after every containment/protection check has
    passed.  A symlink/junction escaping the workspace is therefore denied
    without touching the target file.
    """
    effective_guard = guard if guard is not None else PathGuard(path.parent)
    parent_check = effective_guard.check(path.parent, operation="write")
    if parent_check.denied:
        raise PermissionError(
            f"cannot create memory directory {path.parent}: "
            f"{parent_check.reason or 'denied'}"
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        with open_verified(
            path,
            "w",
            guard=effective_guard,
            operation="write",
            confirmed=True,
        ) as handle:
            handle.write(text)
    except PermissionError:
        raise
    except Exception as exc:
        raise PermissionError(f"cannot write memory file {path}: {exc}") from exc


def render_checkpoint_blocks(
    *,
    goal: str,
    done: list[str] | tuple[str, ...] = (),
    blockers: list[str] | tuple[str, ...] = (),
    files: list[str] | tuple[str, ...] = (),
    next_step: str = "",
) -> str:
    """Render the five PRD checkpoint blocks in a deterministic order."""
    goal_text = " ".join(str(goal or "").split())[:_CHECKPOINT_MAX_GOAL_CHARS]
    lines: list[str] = ["# Checkpoint", "", f"## {CHECKPOINT_HEADINGS[0]}", goal_text or "-"]
    lines += ["", f"## {CHECKPOINT_HEADINGS[1]}"]
    done_items = [str(item).strip() for item in done if str(item).strip()]
    done_items = done_items[:_CHECKPOINT_MAX_DONE_POINTS]
    if done_items:
        lines.extend(f"- {item}" for item in done_items)
    else:
        lines.append("- (belum ada)")
    lines += ["", f"## {CHECKPOINT_HEADINGS[2]}"]
    blocker_items = [str(item).strip() for item in blockers if str(item).strip()]
    if blocker_items:
        lines.extend(f"- {item}" for item in blocker_items)
    else:
        lines.append("- (tidak ada)")
    lines += ["", f"## {CHECKPOINT_HEADINGS[3]}"]
    file_items = [str(item).strip() for item in files if str(item).strip()]
    if file_items:
        lines.extend(f"- {item}" for item in file_items)
    else:
        lines.append("- (belum ada)")
    lines += ["", f"## {CHECKPOINT_HEADINGS[4]}"]
    step_text = " ".join(str(next_step or "").split())
    lines.append(step_text or "- (tentukan langkah berikutnya)")
    return "\n".join(lines).rstrip() + "\n"


def bound_checkpoint_text(
    text: str,
    *,
    max_tokens: int = 600,
    max_lines: int = 60,
) -> str:
    """Normalize and hard-cap checkpoint text to configured token/line budgets."""
    sanitized = sanitize_checkpoint_text(text)
    normalized = (
        str(sanitized or "")
        .replace("\r\n", "\n")
        .replace("\r", "\n")
        .strip()
    )
    if not normalized:
        return ""
    max_lines = max(1, int(max_lines))
    max_chars = max(1, int(max_tokens) * 4)
    lines: list[str] = []
    chars = 0
    for raw_line in normalized.split("\n"):
        line = raw_line.rstrip()
        if len(lines) >= max_lines:
            break
        remaining = max_chars - chars
        if remaining <= 0:
            break
        addition = len(line) + (1 if lines else 0)
        if addition <= remaining:
            lines.append(line)
            chars += addition
        else:
            allowed = max(0, remaining - (1 if lines else 0))
            if allowed > 0:
                lines.append(line[:allowed].rstrip())
            break
    bounded = "\n".join(lines).rstrip()
    if not bounded.strip():
        return ""
    # Re-add a compact five-block scaffold if a worker response omitted headings.
    missing = [
        heading
        for heading in CHECKPOINT_HEADINGS
        if f"## {heading}" not in bounded
    ]
    if missing and len(lines) < max_lines:
        extra: list[str] = []
        for heading in missing:
            if len(lines) + len(extra) >= max_lines:
                break
            extra.append(f"## {heading}")
        if extra:
            candidate = bounded + "\n\n" + "\n".join(extra)
            remaining = max_chars - len(bounded)
            if remaining > 2:
                bounded = candidate[:max_chars].rstrip()
    return bounded + ("\n" if bounded else "")


def write_checkpoint_file(
    workspace: str | os.PathLike[str],
    text: str,
    *,
    config: Mapping[str, Any] | None,
    vault: LocalTokenVault,
    guard: PathGuard | None = None,
) -> Path:
    """Overwrite the configured checkpoint file with bounded scrubbed text."""
    root = Path(workspace).resolve()
    memory_cfg = (config or {}).get("memory", {}) if isinstance(config, Mapping) else {}
    filename = str(
        (memory_cfg or {}).get("checkpoint_file", "AGENTS_CHECKPOINT.md")
        if isinstance(memory_cfg, Mapping)
        else "AGENTS_CHECKPOINT.md"
    )
    path = _safe_memory_path(root, filename)
    max_lines = int(
        (memory_cfg or {}).get("checkpoint_max_lines", 60)
        if isinstance(memory_cfg, Mapping)
        else 60
    )
    max_tokens = int(
        (memory_cfg or {}).get("checkpoint_max_tokens", 600)
        if isinstance(memory_cfg, Mapping)
        else 600
    )
    bounded = bound_checkpoint_text(text, max_tokens=max_tokens, max_lines=max_lines)
    scrubbed = vault.scrub(bounded, origin_path=path)
    guard = guard or PathGuard(root, config=config)
    try:
        with open_verified(path, "w", guard=guard, operation="write", confirmed=True) as handle:
            handle.write(scrubbed.text)
    except Exception as exc:  # pragma: no cover - surfaced to caller as error
        raise PermissionError(f"cannot write checkpoint {path}: {exc}") from exc
    return path


class LearningsViewDenied(PermissionError):
    """Raised when the user has not explicitly approved viewing learnings."""


@dataclass
class MemoryRoiGuard:
    """Track whether injected learnings earn their token budget (FR-27)."""

    max_pct: float = 3.0
    session_budget_tokens: int = 0
    injection_tokens: int = 0
    repeat_errors: int = 0
    repeat_error_reduced: bool = False

    @classmethod
    def from_config(cls, config: Mapping[str, Any] | None) -> "MemoryRoiGuard":
        memory = (config or {}).get("memory", {}) if isinstance(config, Mapping) else {}
        raw = (memory or {}).get("net_memory_roi_max_pct", 3.0) if isinstance(memory, Mapping) else 3.0
        try:
            max_pct = float(raw)
        except (TypeError, ValueError):
            max_pct = 3.0
        return cls(max_pct=max_pct)

    def reset_task(self) -> None:
        self.repeat_errors = 0
        self.repeat_error_reduced = False

    def record_session_budget(self, tokens: int | float) -> None:
        self.session_budget_tokens = max(
            self.session_budget_tokens, int(round(float(tokens or 0)))
        )

    def record_injection(self, tokens: int) -> None:
        self.injection_tokens += max(0, int(tokens or 0))

    def record_repeat_error(self) -> None:
        self.repeat_errors += 1

    def record_retry_reduction(self) -> None:
        self.repeat_error_reduced = True

    def injection_pct(self, budget_tokens: int | None = None) -> float:
        budget = (
            self.session_budget_tokens
            if budget_tokens is None
            else int(budget_tokens)
        )
        if budget <= 0:
            return 0.0
        return (float(self.injection_tokens) / float(budget)) * 100.0

    def effective_top_k(
        self, base_top_k: int = 5, *, budget_tokens: int | None = None
    ) -> int:
        base = max(0, int(base_top_k))
        if base <= 2:
            return base
        if self.repeat_error_reduced:
            return base
        if self.injection_pct(budget_tokens) > self.max_pct:
            return 2
        return base


class MemoryStore:
    """Cold SQLite learning storage, promotion gate and bounded hot view."""

    def __init__(
        self,
        workspace: str | os.PathLike[str],
        config: Mapping[str, Any] | None,
        vault: LocalTokenVault,
        conn: sqlite3.Connection,
    ) -> None:
        self.workspace = Path(workspace).resolve()
        self.config = config or {}
        self.vault = vault
        self.conn = conn
        self.guard = PathGuard(
            self.workspace,
            config=self.config if isinstance(self.config, Mapping) else None,
        )
        memory = self.config.get("memory", {}) if isinstance(self.config, Mapping) else {}
        memory = memory if isinstance(memory, Mapping) else {}
        self.learnings_file = str(memory.get("learnings_file", "AGENT_LEARNINGS.md"))
        self.max_active_rules = max(1, int(memory.get("learnings_max_active_rules", 30)))
        self.promote_after_hits = max(1, int(memory.get("learnings_promote_after_hits", 2)))
        self.graduate_after_hits = max(1, int(memory.get("learnings_graduate_tier0_hits", 3)))
        self.evict_days = max(0, int(memory.get("learnings_evict_days", 60)))

    # --- Cold storage / promotion gate ------------------------------------

    @staticmethod
    def signature(error: str) -> tuple[str, str]:
        normalized = normalize_error(error)
        digest = hashlib.sha256(normalized.encode("utf-8")).hexdigest()[:32]
        return digest, normalized

    def _get_by_hash(self, signature_hash: str) -> dict[str, Any] | None:
        row = self.conn.execute(
            "SELECT * FROM agent_learnings WHERE signature_hash = ?",
            (signature_hash,),
        ).fetchone()
        return dict(row) if row is not None else None

    def _get_by_id(self, learning_id: str) -> dict[str, Any] | None:
        row = self.conn.execute(
            "SELECT * FROM agent_learnings WHERE learning_id = ?",
            (learning_id,),
        ).fetchone()
        return dict(row) if row is not None else None

    def _next_status(
        self,
        hits: int,
        category: str,
        current: str | None,
        *,
        quarantined: bool = False,
    ) -> str:
        if current in {"rejected", "archived", "graduated_tier0"}:
            return str(current)
        if quarantined:
            # Instruction-like text from untrusted tool output is quarantined
            # in cold storage and never auto-proposed/auto-injected.
            return "hot_md" if current == "hot_md" else "cold"
        if hits >= self.graduate_after_hits:
            return "graduated_tier0"
        if current == "hot_md":
            return "hot_md"
        if hits >= self.promote_after_hits or (
            category in FATAL_CATEGORIES and hits >= 1
        ):
            return "proposed"
        return "cold"

    def _rule_line(
        self,
        *,
        error: str,
        category: str,
        tool: str | None,
        source_path: str | None,
        hits: int,
        dep_constraint: str | None,
        quarantined: bool = False,
    ) -> ScrubbedText:
        language = _lang_for_path(source_path)
        scope = f"{language}/{tool or 'core'}"
        summary = " ".join(str(error or "").split())[:140]
        dep = f" | dep:{dep_constraint}" if dep_constraint else ""
        source = ""
        if source_path:
            cleaned_source = re.sub(r"[^A-Za-z0-9_.-]", "_", Path(str(source_path)).name)[:60]
            source = f" | src:{cleaned_source}"
        prefix = "[QUARANTINED] " if quarantined else ""
        line = f"{prefix}[{scope}] #{category} | {summary} | hits:{hits}{dep}{source}"
        from delta_harness.compiler.jit_rules import sanitize_untrusted_text

        return self.vault.scrub(sanitize_untrusted_text(line))

    def _scope_tags(
        self,
        *,
        category: str,
        tool: str | None,
        source_path: str | None,
    ) -> ScrubbedText:
        tags = ",".join(
            [
                _lang_for_path(source_path),
                category,
                str(tool or "core"),
            ]
        )
        return self.vault.scrub(tags)

    def record_hit(
        self,
        error: str,
        *,
        category: str | None = None,
        tool: str | None = None,
        source_path: str | None = None,
        dep_constraint: str | None = None,
        now: datetime | None = None,
        commit: bool = True,
    ) -> dict[str, Any]:
        """Record one normalized error occurrence and advance the gate."""
        digest, normalized = self.signature(error)
        resolved_category = category or classify_learning(normalized, tool=tool)
        if resolved_category not in _VALID_CATEGORIES:
            resolved_category = "code_error"
        quarantined = is_imperative_learning_text(normalized) or is_imperative_learning_text(
            error
        )
        timestamp = _iso_timestamp(now)
        existing = self._get_by_hash(digest)
        if existing is None:
            learning_id = f"L-{uuid.uuid4().hex[:10]}"
            hits = 1
            status = self._next_status(
                hits, resolved_category, None, quarantined=quarantined
            )
            rule_line = self._rule_line(
                error=normalized,
                category=resolved_category,
                tool=tool,
                source_path=source_path,
                hits=hits,
                dep_constraint=dep_constraint,
                quarantined=quarantined,
            )
            db.insert_agent_learning(
                self.conn,
                learning_id=learning_id,
                signature_hash=digest,
                category=resolved_category,
                scope_tags=self._scope_tags(
                    category=resolved_category,
                    tool=tool,
                    source_path=source_path,
                ),
                rule_line_scrubbed=rule_line,
                dep_constraint=dep_constraint,
                hits=hits,
                tier_status=status,
            )
            self.conn.execute(
                "UPDATE agent_learnings SET last_hit_at = ? WHERE learning_id = ?",
                (timestamp, learning_id),
            )
            if status in {"hot_md", "proposed"}:
                pass
            if commit:
                self.conn.commit()
            return self._get_by_id(learning_id) or {}

        learning_id = str(existing["learning_id"])
        hits = int(existing.get("hits") or 0) + 1
        current_status = str(existing.get("tier_status") or "cold")
        status = self._next_status(
            hits, resolved_category, current_status, quarantined=quarantined
        )
        rule_line = self._rule_line(
            error=normalized,
            category=resolved_category,
            tool=tool,
            source_path=source_path,
            hits=hits,
            dep_constraint=dep_constraint or existing.get("dep_constraint"),
            quarantined=quarantined,
        )
        db.update_agent_learning(
            self.conn,
            learning_id,
            hits=hits,
            tier_status=status,
            rule_line_scrubbed=rule_line,
            last_hit_at=timestamp,
        )
        if current_status != status:
            db.update_agent_learning(
                self.conn,
                learning_id,
                scope_tags=self._scope_tags(
                    category=resolved_category,
                    tool=tool,
                    source_path=source_path,
                ),
            )
        if status != current_status:
            self.write_hot_view_if_exists()
        if commit:
            self.conn.commit()
        return self._get_by_id(learning_id) or {}

    def pending(self) -> list[dict[str, Any]]:
        rows = self.conn.execute(
            "SELECT * FROM agent_learnings WHERE tier_status = 'proposed' "
            "ORDER BY hits DESC, last_hit_at DESC, learning_id ASC"
        ).fetchall()
        return [dict(row) for row in rows]

    def active_hot(self) -> list[dict[str, Any]]:
        rows = self.conn.execute(
            "SELECT * FROM agent_learnings WHERE tier_status = 'hot_md' "
            "ORDER BY hits DESC, last_hit_at DESC, learning_id ASC"
        ).fetchall()
        return [dict(row) for row in rows]

    def by_status(self, status: str) -> list[dict[str, Any]]:
        rows = self.conn.execute(
            "SELECT * FROM agent_learnings WHERE tier_status = ? "
            "ORDER BY hits DESC, last_hit_at DESC, learning_id ASC",
            (status,),
        ).fetchall()
        return [dict(row) for row in rows]

    def _evict_least_recent_hot(self, keep: int) -> list[str]:
        rows = self.conn.execute(
            "SELECT rowid AS _rid, * FROM agent_learnings "
            "WHERE tier_status = 'hot_md'"
        ).fetchall()
        hot = [dict(row) for row in rows]
        if len(hot) <= keep:
            return []
        # Oldest last_hit_at, then lowest hits, then insertion order.
        ordered = sorted(
            hot,
            key=lambda row: (
                str(row.get("last_hit_at") or ""),
                int(row.get("hits") or 0),
                int(row.get("_rid") or 0),
            ),
        )
        archived: list[str] = []
        while len(ordered) > keep:
            victim = ordered.pop(0)
            learning_id = str(victim["learning_id"])
            db.update_agent_learning(self.conn, learning_id, tier_status="archived")
            archived.append(learning_id)
        return archived

    def approve(
        self,
        learning_id: str,
        *,
        rule_line: str | None = None,
        commit: bool = True,
    ) -> dict[str, Any]:
        row = self._get_by_id(learning_id)
        if row is None:
            raise KeyError(f"learning not found: {learning_id}")
        if str(row.get("tier_status")) not in {"hot_md", "proposed", "cold", "rejected"}:
            raise ValueError(f"learning {learning_id} cannot be approved from {row.get('tier_status')}")
        # Enforce the hard cap before activating a new rule.
        if str(row.get("tier_status")) != "hot_md":
            self._evict_least_recent_hot(self.max_active_rules - 1)
        from delta_harness.compiler.jit_rules import sanitize_untrusted_text

        if rule_line is not None:
            scrubbed_line = self.vault.scrub(
                sanitize_untrusted_text(rule_line)
            )
        else:
            # Re-scrub on promotion: the session vault may have registered
            # additional secrets/custom patterns since the cold row was stored.
            scrubbed_line = self.vault.scrub(
                sanitize_untrusted_text(
                    str(row.get("rule_line_scrubbed") or f"[core] | {learning_id}")
                )
            )
        db.update_agent_learning(
            self.conn,
            learning_id,
            tier_status="hot_md",
            rule_line_scrubbed=scrubbed_line,
        )
        self.write_hot_view()
        if commit:
            self.conn.commit()
        return self._get_by_id(learning_id) or {}

    def reject(self, learning_id: str, *, commit: bool = True) -> dict[str, Any]:
        row = self._get_by_id(learning_id)
        if row is None:
            raise KeyError(f"learning not found: {learning_id}")
        db.update_agent_learning(self.conn, learning_id, tier_status="rejected")
        self.write_hot_view_if_exists()
        if commit:
            self.conn.commit()
        return self._get_by_id(learning_id) or {}

    def graduate_tier0(
        self, *, min_hits: int | None = None, commit: bool = True
    ) -> list[str]:
        threshold = self.graduate_after_hits if min_hits is None else max(1, int(min_hits))
        rows = self.conn.execute(
            "SELECT learning_id FROM agent_learnings "
            "WHERE tier_status IN ('hot_md', 'proposed') AND hits >= ? "
            "ORDER BY hits DESC, learning_id ASC",
            (threshold,),
        ).fetchall()
        graduated = [str(row[0]) for row in rows]
        for learning_id in graduated:
            db.update_agent_learning(
                self.conn, learning_id, tier_status="graduated_tier0"
            )
        if graduated:
            self.write_hot_view_if_exists()
            if commit:
                self.conn.commit()
        return graduated

    def tier0_rules(self) -> list[dict[str, Any]]:
        return self.by_status("graduated_tier0")

    def evict_stale(
        self,
        *,
        now: datetime | None = None,
        days: int | None = None,
        commit: bool = True,
    ) -> list[str]:
        window = self.evict_days if days is None else max(0, int(days))
        current = now or datetime.now(timezone.utc)
        if current.tzinfo is None:
            current = current.replace(tzinfo=timezone.utc)
        cutoff = (current.astimezone(timezone.utc) - timedelta(days=window)).strftime(
            "%Y-%m-%dT%H:%M:%S.%fZ"
        )
        rows = self.conn.execute(
            "SELECT learning_id FROM agent_learnings "
            "WHERE tier_status IN ('hot_md', 'proposed') AND last_hit_at < ? "
            "ORDER BY learning_id ASC",
            (cutoff,),
        ).fetchall()
        archived = [str(row[0]) for row in rows]
        for learning_id in archived:
            db.update_agent_learning(
                self.conn, learning_id, tier_status="archived"
            )
        if archived:
            self.write_hot_view_if_exists()
            if commit:
                self.conn.commit()
        return archived

    def evict_changed_dependencies(
        self,
        *,
        versions: Mapping[str, str] | None = None,
        commit: bool = True,
    ) -> list[str]:
        """Archive active rules whose dependency version no longer matches.

        FR-27: a rule tied to ``dep:httpx>=0.27`` is moved to ``archived`` when
        the currently installed dependency version violates that constraint
        (e.g. a downgrade or an incompatible upgrade).  Rules without a
        dependency constraint or whose package cannot be resolved stay active.
        """
        rows = self.conn.execute(
            "SELECT learning_id, dep_constraint, rule_line_scrubbed "
            "FROM agent_learnings "
            "WHERE tier_status IN ('hot_md', 'proposed') "
            "AND (dep_constraint IS NOT NULL OR rule_line_scrubbed LIKE '% dep:%') "
            "ORDER BY learning_id ASC"
        ).fetchall()
        archived: list[str] = []
        for row in rows:
            constraint = row["dep_constraint"]
            if not constraint:
                rule_text = str(row["rule_line_scrubbed"] or "")
                match = re.search(r"(?:^|\|)\s*dep:([^|]+)", rule_text)
                constraint = match.group(1).strip() if match else None
            if not constraint:
                continue
            if dependency_version_changed(constraint, versions):
                learning_id = str(row["learning_id"])
                db.update_agent_learning(
                    self.conn, learning_id, tier_status="archived"
                )
                archived.append(learning_id)
        if archived:
            self.write_hot_view_if_exists()
            if commit:
                self.conn.commit()
        return archived

    # Alias with the alternate wording used in some integrations/tests.
    evict_dependency_changes = evict_changed_dependencies

    # --- Compiled hot view -------------------------------------------------

    def render_hot_view(self) -> ScrubbedText:
        active = self.active_hot()
        lines = ["# Auto-Learnings", ""]
        if not active:
            lines.append("<!-- belum ada rule yang disetujui -->")
        else:
            from delta_harness.compiler.jit_rules import sanitize_untrusted_text

            for row in active[: self.max_active_rules]:
                rule = sanitize_untrusted_text(
                    str(row.get("rule_line_scrubbed") or "").strip()
                )
                if not rule:
                    rule = f"[core] | {row.get('learning_id')}"
                lines.append(f"- {rule}")
        return self.vault.scrub("\n".join(lines).rstrip() + "\n")

    def write_hot_view(self) -> Path:
        path = _safe_memory_path(self.workspace, self.learnings_file)
        content = self.render_hot_view()
        _atomic_overwrite(path, content.text, guard=self.guard)
        return path

    def write_hot_view_if_exists(self) -> Path | None:
        path = _safe_memory_path(self.workspace, self.learnings_file)
        if not path.exists():
            return None
        return self.write_hot_view()

    def learnings_view_path(self) -> Path:
        return _safe_memory_path(self.workspace, self.learnings_file)

    def read_hot_view(
        self,
        *,
        approve_view: Callable[[str], bool] | None = None,
    ) -> ScrubbedText:
        """Read the compiled view only after explicit user approval."""
        prompt = (
            "Tampilkan isi AGENT_LEARNINGS.md? Teks ini berasal dari output tool "
            "yang tidak tepercaya."
        )
        if approve_view is None:
            raise LearningsViewDenied("explicit approval is required to view learnings")
        try:
            approved = bool(approve_view(prompt))
        except (EOFError, KeyboardInterrupt):
            approved = False
        if not approved:
            raise LearningsViewDenied("learnings view was not approved")
        path = self.learnings_view_path()
        if not path.is_file():
            return self.vault.scrub("")
        try:
            content = path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            return self.vault.scrub("")
        return self.vault.scrub(content)

    def tier0_warnings(self, text: str) -> list[str]:
        """Return warnings when text matches graduated Tier 0 learning rules."""
        warnings: list[str] = []
        lowered = str(text or "").lower()
        if not lowered:
            return warnings
        for row in self.tier0_rules():
            rule = str(row.get("rule_line_scrubbed") or "")
            # Use the distinctive summary part between the first and last pipes.
            parts = [part.strip() for part in rule.split("|")]
            needle = parts[1].lower() if len(parts) >= 2 else ""
            needle = re.sub(r"\s+", " ", needle)
            if len(needle) >= 8 and needle in lowered:
                warnings.append(
                    f"Tier 0 rule {row.get('learning_id')}: {rule}"
                )
        return warnings


def _iso_timestamp(now: datetime | None = None) -> str:
    current = now or datetime.now(timezone.utc)
    if current.tzinfo is None:
        current = current.replace(tzinfo=timezone.utc)
    return current.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + "Z"
