"""Budget, loop, and context-fence guard (FR-11) plus error normalization."""

from __future__ import annotations

import hashlib
import re
import sqlite3
from collections.abc import Mapping
from datetime import date
from pathlib import Path
from typing import Any

from delta_harness.compiler.vault import strip_ansi
from delta_harness.config import ConfigError, load_config


def _positive_int_setting(
    mapping: Mapping[str, Any], key: str, default: int, *, label: str
) -> int:
    value = mapping.get(key, default)
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ConfigError(f"{label}.{key} must be a positive integer")
    return int(value)

__all__ = [
    "BudgetGuard",
    "ContextFenceExceeded",
    "DailyBudgetExceeded",
    "GuardViolation",
    "LoopGuard",
    "RepeatedErrorLoop",
    "TokenBudgetExceeded",
    "TurnLimitExceeded",
    "error_signature",
    "error_signature_hash",
    "normalize_error",
    "usage_budget_units",
    "weighted_tokens",
]


class GuardViolation(RuntimeError):
    """Raised when a guard limit is reached and the session must stop."""

    def __init__(
        self,
        message: str,
        *,
        reason: str = "guard",
        limit: float | int | None = None,
        current: float | int | None = None,
    ) -> None:
        super().__init__(message)
        self.reason = reason
        self.limit = limit
        self.current = current


class TurnLimitExceeded(GuardViolation):
    pass


class TokenBudgetExceeded(GuardViolation):
    pass


class DailyBudgetExceeded(GuardViolation):
    pass


class ContextFenceExceeded(GuardViolation):
    pass


class RepeatedErrorLoop(GuardViolation):
    def __init__(self, signature: str, count: int, limit: int) -> None:
        super().__init__(
            f"same error repeated {count} times (limit {limit}); stopping to ask user",
            reason="loop_guard",
            limit=limit,
            current=count,
        )
        self.signature = signature
        self.count = count


_TS_RE = re.compile(
    r"\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}:\d{2}(?:[.,]\d+)?(?:Z|[+-]\d{2}:?\d{2})?"
)
_TIME_RE = re.compile(r"\b\d{1,2}:\d{2}:\d{2}(?:[.,]\d+)?\b")
_LINE_WORD_RE = re.compile(r"\b(?:line|ln|baris)\s*[:=]?\s*\d+\b", re.IGNORECASE)
_LINE_COLON_RE = re.compile(r"(?<=[\w.\-/\\]):\d+(?::\d+)?\b")
_LINE_L_RE = re.compile(r"\bL\d+(?:-L?\d+)?\b")
_PID_RE = re.compile(r"\b(?:pid|process|proc)\s*[=:#]?\s*\d+\b", re.IGNORECASE)
_PTR_RE = re.compile(r"0x[0-9a-fA-F]+")
_UUID_RE = re.compile(
    r"\b[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}\b"
)
_SEC_PLACEHOLDER_RE = re.compile(r"\[SEC_\d+\]", re.IGNORECASE)


def normalize_error(error: str) -> str:
    """Normalize volatile details (timestamps, line numbers, PIDs, pointers)."""
    text = strip_ansi(str(error or ""))
    text = _SEC_PLACEHOLDER_RE.sub("[SEC_<n>]", text)
    text = _TS_RE.sub("<ts>", text)
    text = _TIME_RE.sub("<time>", text)
    text = _LINE_WORD_RE.sub("line <n>", text)
    text = _LINE_COLON_RE.sub("", text)
    text = _LINE_L_RE.sub("L<n>", text)
    text = _PID_RE.sub("pid <n>", text)
    text = _PTR_RE.sub("0xPTR", text)
    text = _UUID_RE.sub("<uuid>", text)
    text = re.sub(r"\s+", " ", text).strip().lower()
    return text


def error_signature(error: str) -> str:
    return normalize_error(error)


def error_signature_hash(error: str) -> str:
    return hashlib.sha256(normalize_error(error).encode("utf-8")).hexdigest()[:16]


class LoopGuard:
    """Detect the same normalized error repeating ``max_same_error`` times."""

    def __init__(self, max_same_error: int = 3) -> None:
        self.max_same_error = max(1, int(max_same_error))
        self._counts: dict[str, int] = {}
        self.last_signature: str | None = None

    def reset(self) -> None:
        self._counts.clear()
        self.last_signature = None

    def acknowledge(self, error: str | None = None) -> None:
        if error is None:
            self._counts.clear()
            self.last_signature = None
            return
        sig = normalize_error(error)
        self._counts.pop(sig, None)
        if self.last_signature == sig:
            self.last_signature = None

    def record_error(self, error: str | None) -> int:
        if not error or not str(error).strip():
            return 0
        sig = normalize_error(error)
        count = self._counts.get(sig, 0) + 1
        self._counts[sig] = count
        self.last_signature = sig
        return count

    def count_for(self, error: str) -> int:
        return self._counts.get(normalize_error(error), 0)

    @property
    def max_count(self) -> int:
        return max(self._counts.values(), default=0)

    def check(self, error: str) -> int:
        count = self.record_error(error)
        if count >= self.max_same_error:
            raise RepeatedErrorLoop(normalize_error(error), count, self.max_same_error)
        return count


def weighted_tokens(
    input_tokens: int | None,
    cached_tokens: int | None = 0,
    cache_write_tokens: int | None = 0,
    output_tokens: int | None = 0,
) -> float:
    """Budget unit: ``T_miss + 0.25 * T_hit + output``."""
    if input_tokens is None or output_tokens is None:
        raise ValueError("input_tokens and output_tokens must not be None")
    cached = max(0, int(cached_tokens or 0))
    cache_write = max(0, int(cache_write_tokens or 0))
    t_miss = max(0, int(input_tokens) - cached - cache_write)
    return float(t_miss) + 0.25 * float(cached) + float(output_tokens)


def _usage_field(usage: Any, name: str, default: Any = None) -> Any:
    if isinstance(usage, Mapping):
        return usage.get(name, default)
    return getattr(usage, name, default)


def usage_budget_units(usage: Any) -> float | None:
    """Return weighted budget units, or None when usage/tokens are unknown."""
    status = _usage_field(usage, "usage_status", None)
    if status is None:
        usage_metrics = _usage_field(usage, "usage", None)
        if usage_metrics is not None:
            usage = usage_metrics
            status = _usage_field(usage, "usage_status", "unknown")
    if status in ("unknown", "failed"):
        return None
    input_tokens = _usage_field(usage, "input_tokens", None)
    output_tokens = _usage_field(usage, "output_tokens", None)
    if input_tokens is None or output_tokens is None:
        return None
    cached = _usage_field(usage, "cached_tokens", 0) or 0
    cache_write = _usage_field(usage, "cache_write_tokens", 0) or 0
    t_miss = _usage_field(usage, "t_miss", None)
    if t_miss is None:
        t_miss = max(0, int(input_tokens) - int(cached) - int(cache_write))
    return float(max(0, int(t_miss))) + 0.25 * float(cached) + float(output_tokens)


class BudgetGuard:
    """Enforce FR-11 limits: turns, task tokens, daily tokens, loops, context."""

    def __init__(
        self,
        config: Mapping[str, Any] | None = None,
        *,
        usage_db_path: str | Path | None = None,
        today: str | None = None,
    ) -> None:
        cfg: Mapping[str, Any] = config if config is not None else load_config()
        guard_cfg = cfg.get("guard", {}) or {}
        runtime_cfg = cfg.get("runtime", {}) or {}
        ledger_cfg = cfg.get("ledger", {}) or {}
        models_cfg = cfg.get("models", {}) or {}
        executor_cfg = models_cfg.get("executor", {}) or {}

        self.max_turns_per_task = _positive_int_setting(
            guard_cfg, "max_turns_per_task", 30, label="guard"
        )
        self.max_tokens_per_task = _positive_int_setting(
            guard_cfg, "max_tokens_per_task", 500_000, label="guard"
        )
        self.max_same_error = _positive_int_setting(
            guard_cfg, "max_same_error", 3, label="guard"
        )
        self.max_tokens_per_day = _positive_int_setting(
            guard_cfg, "max_tokens_per_day", 2_000_000, label="guard"
        )
        self.safety_margin_tokens = int(ledger_cfg.get("safety_margin_tokens", 4_000))
        self.context_limit = int(executor_cfg.get("context_limit", 120_000))
        self.output_limit = int(executor_cfg.get("output_limit", 16_000))

        db_path = usage_db_path if usage_db_path is not None else runtime_cfg.get(
            "global_usage_db"
        )
        self.usage_db_path = Path(db_path) if db_path else None
        self._today = today or date.today().isoformat()

        self.loop_guard = LoopGuard(self.max_same_error)
        self.task_id: str | None = None
        self.turns_used = 0
        self.task_budget_used = 0.0
        self.session_budget_used = 0.0
        self.unknown_requests = 0
        self.failed_requests = 0
        self.estimated_unknown_tokens = 0
        self._task_warned: set[float] = set()
        self._daily_warned: set[float] = set()

    def reload_config(self, config: Mapping[str, Any]) -> None:
        """Refresh config-derived limits while preserving session counters."""
        cfg: Mapping[str, Any] = config
        guard_cfg = cfg.get("guard", {}) or {}
        ledger_cfg = cfg.get("ledger", {}) or {}
        models_cfg = cfg.get("models", {}) or {}
        executor_cfg = models_cfg.get("executor", {}) or {}
        self.max_turns_per_task = _positive_int_setting(
            guard_cfg, "max_turns_per_task", 30, label="guard"
        )
        self.max_tokens_per_task = _positive_int_setting(
            guard_cfg, "max_tokens_per_task", 500_000, label="guard"
        )
        self.max_same_error = _positive_int_setting(
            guard_cfg, "max_same_error", 3, label="guard"
        )
        self.max_tokens_per_day = _positive_int_setting(
            guard_cfg, "max_tokens_per_day", 2_000_000, label="guard"
        )
        self.safety_margin_tokens = int(
            ledger_cfg.get("safety_margin_tokens", 4_000)
        )
        self.context_limit = int(executor_cfg.get("context_limit", 120_000))
        self.output_limit = int(executor_cfg.get("output_limit", 16_000))
        self.loop_guard.max_same_error = max(1, int(self.max_same_error))

    # --- Task lifecycle ---------------------------------------------------

    def reset_task(self, task_id: str | None = None) -> None:
        self.task_id = task_id
        self.turns_used = 0
        self.task_budget_used = 0.0
        self.unknown_requests = 0
        self.failed_requests = 0
        self.estimated_unknown_tokens = 0
        self._task_warned.clear()
        self.loop_guard.reset()

    def check_turn(self) -> None:
        if self.turns_used >= self.max_turns_per_task:
            raise TurnLimitExceeded(
                f"turn limit reached: {self.turns_used}/{self.max_turns_per_task}",
                reason="max_turns_per_task",
                limit=self.max_turns_per_task,
                current=self.turns_used,
            )

    def start_turn(self) -> int:
        self.check_turn()
        self.turns_used += 1
        return self.turns_used

    def add_usage(
        self, usage: Any, *, estimate_tokens: int = 0
    ) -> float | None:
        """Account one LLM response; unknown usage is recorded, never zeroed."""
        status = _usage_field(usage, "usage_status", None)
        if status is None:
            metrics = _usage_field(usage, "usage", None)
            if metrics is not None:
                usage = metrics
                status = _usage_field(usage, "usage_status", "unknown")
        if status == "failed":
            self.failed_requests += 1
            return None
        units = usage_budget_units(usage)
        if status == "unknown" or units is None:
            self.unknown_requests += 1
            estimate = max(0, int(estimate_tokens or 0))
            self.estimated_unknown_tokens += estimate
            if estimate:
                self.task_budget_used += float(estimate)
                self.session_budget_used += float(estimate)
            self.check_task_budget()
            return None
        self.task_budget_used += units
        self.session_budget_used += units
        self.check_task_budget()
        return units

    def check_task_budget(self) -> None:
        if self.task_budget_used >= max(1, self.max_tokens_per_task):
            raise TokenBudgetExceeded(
                f"task token budget reached: {self.task_budget_used:.1f}/"
                f"{self.max_tokens_per_task}",
                reason="max_tokens_per_task",
                limit=self.max_tokens_per_task,
                current=self.task_budget_used,
            )

    # --- FR-18 budget threshold warnings -----------------------------------

    def check_budget_warnings(self, daily_used: float | None = None) -> list[str]:
        """Return newly crossed 50%/80% warnings, once per threshold.

        Task thresholds reset with :meth:`reset_task`; daily thresholds are
        emitted once per guard instance (one session).
        """
        warnings: list[str] = []
        task_limit = max(1, self.max_tokens_per_task)
        task_ratio = self.task_budget_used / task_limit
        for threshold in (0.5, 0.8):
            if task_ratio >= threshold and threshold not in self._task_warned:
                self._task_warned.add(threshold)
                warnings.append(
                    f"Peringatan budget tugas: {int(threshold * 100)}% terpakai "
                    f"({self.task_budget_used:.0f}/{task_limit} token)."
                )
        used = self.daily_tokens_used() if daily_used is None else float(daily_used)
        daily_limit = max(1, self.max_tokens_per_day)
        daily_ratio = used / daily_limit
        for threshold in (0.5, 0.8):
            if daily_ratio >= threshold and threshold not in self._daily_warned:
                self._daily_warned.add(threshold)
                warnings.append(
                    f"Peringatan budget harian: {int(threshold * 100)}% terpakai "
                    f"({used:.0f}/{daily_limit} token)."
                )
        return warnings

    # --- Daily budget from global_usage.db ---------------------------------

    def daily_tokens_used(self, today: str | None = None) -> float:
        path = self.usage_db_path
        if path is None or not path.exists():
            return 0.0
        day = today or self._today
        try:
            conn = sqlite3.connect(path)
        except sqlite3.Error:
            return 0.0
        conn.row_factory = sqlite3.Row
        try:
            rows = conn.execute(
                "SELECT input_tokens, cached_tokens, cache_write_tokens, "
                "output_tokens, usage_status FROM llm_usage_events "
                "WHERE source = ? AND recorded_date = ?",
                ("delta_harness", day),
            ).fetchall()
        except sqlite3.Error:
            return 0.0
        finally:
            conn.close()
        total = 0.0
        for row in rows:
            if row["usage_status"] in ("unknown", "failed"):
                continue
            if row["input_tokens"] is None and row["output_tokens"] is None:
                continue
            total += weighted_tokens(
                row["input_tokens"] or 0,
                row["cached_tokens"] or 0,
                row["cache_write_tokens"] or 0,
                row["output_tokens"] or 0,
            )
        return total

    def check_daily(self, today: str | None = None) -> float:
        used = self.daily_tokens_used(today)
        if used >= max(1, self.max_tokens_per_day):
            raise DailyBudgetExceeded(
                f"daily token budget reached: {used:.1f}/{self.max_tokens_per_day}",
                reason="max_tokens_per_day",
                limit=self.max_tokens_per_day,
                current=used,
            )
        return used

    # --- Context fence -----------------------------------------------------

    def context_fence_tokens(
        self,
        *,
        context_limit: int | None = None,
        output_limit: int | None = None,
    ) -> int:
        cl = self.context_limit if context_limit is None else int(context_limit)
        ol = self.output_limit if output_limit is None else int(output_limit)
        return max(0, cl - ol - self.safety_margin_tokens)

    @property
    def context_fence(self) -> int:
        return self.context_fence_tokens()

    def check_context(
        self,
        estimated_tokens: int,
        *,
        context_limit: int | None = None,
        output_limit: int | None = None,
    ) -> None:
        fence = self.context_fence_tokens(
            context_limit=context_limit, output_limit=output_limit
        )
        if int(estimated_tokens) > fence:
            raise ContextFenceExceeded(
                f"context fence exceeded: estimated {int(estimated_tokens)} tokens > "
                f"fence {fence} (context_limit - output_limit - safety_margin); "
                "request blocked because automatic Epoch Flush is not available in v0.1",
                reason="context_fence",
                limit=fence,
                current=int(estimated_tokens),
            )

    # --- Loop guard --------------------------------------------------------

    def record_error(self, error: str | None) -> int:
        return self.loop_guard.record_error(error)

    def check_error(self, error: str) -> int:
        return self.loop_guard.check(error)

    def acknowledge_error(self, error: str | None = None) -> None:
        self.loop_guard.acknowledge(error)

    def before_request(
        self,
        *,
        estimated_tokens: int | None = None,
        context_limit: int | None = None,
        output_limit: int | None = None,
    ) -> None:
        """Check every pre-request limit in a deterministic order."""
        self.check_turn()
        self.check_daily()
        self.check_task_budget()
        if estimated_tokens is not None:
            self.check_context(
                estimated_tokens,
                context_limit=context_limit,
                output_limit=output_limit,
            )

