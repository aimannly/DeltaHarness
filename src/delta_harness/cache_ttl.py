"""Prompt-cache TTL policies and live countdown helpers.

The two supported wire protocols expose prompt-cache lifetimes differently:

* ``anthropic`` follows the Anthropic Messages SDK: ``cache_control`` accepts
  ``{"type": "ephemeral", "ttl": "5m" | "1h"}`` (5 minutes by default).
* ``openai-compatible`` follows the OpenAI Chat Completions API:
  ``prompt_cache_retention`` accepts ``"in_memory"`` / ``"24h"`` and
  ``prompt_cache_options`` accepts ``{"ttl": "30m" | "12h"}``.  Providers
  without an explicit wire TTL still get a local, documented default and can
  configure any duration for countdown purposes.

The cache lifetime is tracked from the start of the request that wrote or
read the cache (matching Anthropic's guarantee and the safest interpretation
for OpenAI-compatible providers).  A local countdown is derived from that
timestamp; once it reaches zero the UI reports a cache miss until a new
response refreshes the cache entry.
"""

from __future__ import annotations

import math
import re
import time
from dataclasses import dataclass
from typing import Any

__all__ = [
    "ANTHROPIC_TTL_SECONDS",
    "OPENAI_OPTIONS_TTL_SECONDS",
    "OPENAI_RETENTION_SECONDS",
    "CacheTtlPolicy",
    "apply_usage_cache_ttl",
    "format_cache_ttl_detail",
    "format_cache_ttl_short",
    "format_countdown",
    "normalize_anthropic_ttl",
    "parse_ttl_duration",
    "remaining_seconds",
    "resolve_cache_ttl_policy",
]

ANTHROPIC_TTL_SECONDS: dict[str, int] = {"5m": 300, "1h": 3600}
OPENAI_RETENTION_SECONDS: dict[str, int] = {"in_memory": 300, "24h": 86_400}
OPENAI_OPTIONS_TTL_SECONDS: dict[str, int] = {"30m": 1_800, "12h": 43_200}

_DURATION_RE = re.compile(r"^(?P<value>\d+)\s*(?P<unit>[smhd])$", re.IGNORECASE)
_UNIT_SECONDS = {"s": 1, "m": 60, "h": 3600, "d": 86_400}


@dataclass(frozen=True)
class CacheTtlPolicy:
    """Resolved prompt-cache lifetime for one provider binding."""

    protocol: str
    seconds: int
    label: str
    api: str = "client_assumed"
    wire_value: str | None = None
    explicit: bool = False

    @property
    def sends_anthropic_ttl(self) -> bool:
        return self.api == "anthropic_ttl" and bool(self.wire_value)

    @property
    def sends_openai_retention(self) -> bool:
        return self.api == "openai_retention" and bool(self.wire_value)

    @property
    def sends_openai_options(self) -> bool:
        return self.api == "openai_options" and bool(self.wire_value)


def parse_ttl_duration(value: Any) -> int:
    """Parse ``5m`` / ``1h`` / ``65s`` / ``1d`` or positive seconds."""
    if isinstance(value, bool):
        raise ValueError("TTL must not be a boolean")
    if isinstance(value, (int, float)):
        seconds = int(value)
        if seconds <= 0 or float(value) != float(seconds):
            raise ValueError("TTL must be a positive whole number of seconds")
        return seconds
    if not isinstance(value, str):
        raise ValueError("TTL must be a duration string or positive seconds")
    text = value.strip().lower()
    if not text:
        raise ValueError("TTL must not be empty")
    if text.isdigit():
        seconds = int(text)
        if seconds <= 0:
            raise ValueError("TTL must be greater than zero")
        return seconds
    if text in OPENAI_RETENTION_SECONDS:
        return OPENAI_RETENTION_SECONDS[text]
    match = _DURATION_RE.fullmatch(text)
    if match is None:
        raise ValueError(
            f"invalid TTL {value!r}; use e.g. '5m', '1h', '65s', 'in_memory', or '24h'"
        )
    seconds = int(match.group("value")) * _UNIT_SECONDS[match.group("unit").lower()]
    if seconds <= 0:
        raise ValueError("TTL must be greater than zero")
    return seconds


def _format_duration_label(seconds: int) -> str:
    if seconds % 86_400 == 0:
        return f"{seconds // 86_400}d"
    if seconds % 3600 == 0:
        return f"{seconds // 3600}h"
    if seconds % 60 == 0:
        return f"{seconds // 60}m"
    return f"{seconds}s"


def normalize_anthropic_ttl(value: Any) -> tuple[int, str]:
    """Return ``(seconds, wire_label)`` for Anthropic cache_control TTL.

    Only the SDK-supported ``5m`` and ``1h`` values are accepted.  Numeric or
    duration aliases resolving to the same lifetimes are normalized.
    """
    if value is None:
        return ANTHROPIC_TTL_SECONDS["5m"], "5m"
    seconds = parse_ttl_duration(value)
    for label, known in ANTHROPIC_TTL_SECONDS.items():
        if seconds == known:
            return known, label
    raise ValueError(
        "Anthropic prompt_cache_ttl must be '5m' or '1h'; "
        f"got {value!r}"
    )


def resolve_cache_ttl_policy(
    protocol: str,
    *,
    preset: str | None = None,
    configured: Any = None,
) -> CacheTtlPolicy:
    """Map configuration to a wire-compatible TTL policy and countdown seconds."""
    normalized_protocol = str(protocol or "openai-compatible").strip().lower()
    if normalized_protocol == "anthropic":
        seconds, wire = normalize_anthropic_ttl(configured)
        return CacheTtlPolicy(
            protocol="anthropic",
            seconds=seconds,
            label=wire,
            api="anthropic_ttl",
            wire_value=wire,
            explicit=configured is not None,
        )

    # OpenAI-compatible protocol.
    if configured is None:
        if str(preset or "").strip().lower() == "deepseek":
            # Verified in PRD Phase 0: DeepSeek minimum TTL is 65 seconds.
            return CacheTtlPolicy(
                protocol="openai-compatible",
                seconds=65,
                label="65s",
                api="client_assumed",
                wire_value=None,
                explicit=False,
            )
        return CacheTtlPolicy(
            protocol="openai-compatible",
            seconds=300,
            label="5m",
            api="client_assumed",
            wire_value=None,
            explicit=False,
        )

    if isinstance(configured, bool):
        raise ValueError("TTL must not be a boolean")
    text = str(configured).strip().lower() if isinstance(configured, str) else configured
    if isinstance(text, str):
        if text == "in_memory":
            return CacheTtlPolicy(
                protocol="openai-compatible",
                seconds=OPENAI_RETENTION_SECONDS["in_memory"],
                label="in_memory",
                api="openai_retention",
                wire_value="in_memory",
                explicit=True,
            )
        if text == "24h":
            return CacheTtlPolicy(
                protocol="openai-compatible",
                seconds=OPENAI_RETENTION_SECONDS["24h"],
                label="24h",
                api="openai_retention",
                wire_value="24h",
                explicit=True,
            )
        if text in {"30m", "12h"}:
            return CacheTtlPolicy(
                protocol="openai-compatible",
                seconds=OPENAI_OPTIONS_TTL_SECONDS[text],
                label=text,
                api="openai_options",
                wire_value=text,
                explicit=True,
            )
    seconds = parse_ttl_duration(text)
    return CacheTtlPolicy(
        protocol="openai-compatible",
        seconds=seconds,
        label=_format_duration_label(seconds),
        api="client_assumed",
        wire_value=None,
        explicit=True,
    )


def apply_usage_cache_ttl(
    usage: Any,
    *,
    protocol: str,
    prompt_caching: bool,
    ttl_seconds: int,
    ttl_label: str,
    ttl_api: str,
    request_started_at: float,
) -> Any:
    """Return a copy of ``usage`` with cache TTL countdown metadata.

    ``usage`` is expected to be a dataclass such as
    :class:`delta_harness.router.UsageMetrics`.  The helper stays duck-typed
    to avoid a circular import with the router module.
    """
    from dataclasses import replace

    if not prompt_caching:
        return replace(
            usage,
            cache_ttl_seconds=0,
            cache_ttl_label=None,
            cache_ttl_api="disabled",
            cache_expires_at=None,
            cache_status="disabled",
        )

    effective_seconds = max(1, int(ttl_seconds or 0))
    base_updates = {
        "cache_ttl_seconds": effective_seconds,
        "cache_ttl_label": str(ttl_label or _format_duration_label(effective_seconds)),
        "cache_ttl_api": str(ttl_api or "client_assumed"),
    }
    status = str(getattr(usage, "usage_status", "unknown") or "unknown")
    if status != "exact":
        return replace(
            usage,
            **base_updates,
            cache_expires_at=None,
            cache_status="unknown",
        )

    cached = max(0, int(getattr(usage, "cached_tokens", 0) or 0))
    written = max(0, int(getattr(usage, "cache_write_tokens", 0) or 0))
    if cached > 0:
        cache_status = "hit"
    elif written > 0:
        cache_status = "written"
    else:
        cache_status = "miss"
    expires_at = (
        float(request_started_at) + effective_seconds
        if cache_status in {"hit", "written"}
        else None
    )
    return replace(
        usage,
        **base_updates,
        cache_expires_at=expires_at,
        cache_status=cache_status,
    )


def remaining_seconds(expires_at: float | None, *, now: float | None = None) -> float | None:
    """Return non-negative seconds until cache expiry, or ``None``."""
    if expires_at is None:
        return None
    current = time.time() if now is None else float(now)
    return max(0.0, float(expires_at) - current)


def format_countdown(seconds: float | int) -> str:
    """Format remaining seconds as ``MM:SS`` or ``HH:MM:SS``."""
    total = max(0, int(math.ceil(max(0.0, float(seconds)))))
    hours, remainder = divmod(total, 3600)
    minutes, secs = divmod(remainder, 60)
    if hours:
        return f"{hours:02d}:{minutes:02d}:{secs:02d}"
    return f"{minutes:02d}:{secs:02d}"


def _display_status(
    status: str,
    expires_at: float | None,
    *,
    now: float | None,
) -> tuple[str, str]:
    normalized = str(status or "unknown").strip().lower()
    if normalized == "disabled":
        return "disabled", ""
    if normalized in {"hit", "written"} and expires_at is not None:
        remaining = remaining_seconds(expires_at, now=now)
        if remaining is not None and remaining > 0:
            return "active", format_countdown(remaining)
        return "expired", "expired"
    if normalized in {"expired"}:
        return "expired", "expired"
    if normalized == "miss":
        return "miss", "miss"
    return "unknown", ""


def format_cache_ttl_short(
    *,
    status: str,
    expires_at: float | None,
    now: float | None = None,
) -> str:
    """Compact TUI status-bar text; empty string for unknown legacy state."""
    state, value = _display_status(status, expires_at, now=now)
    if state == "active":
        return value
    if state == "expired":
        return "miss"
    if state == "miss":
        return "miss"
    if state == "disabled":
        return "off"
    return ""


def _ttl_metadata(label: str | None, api: str | None) -> str:
    parts: list[str] = []
    if label:
        parts.append(str(label))
    api_text = str(api or "").strip()
    if api_text == "anthropic_ttl":
        parts.append("anthropic")
    elif api_text in {"openai_retention", "openai_options"}:
        parts.append("openai")
    elif api_text == "client_assumed":
        parts.append("estimasi")
    return ", ".join(parts)


def format_cache_ttl_detail(
    *,
    status: str,
    ttl_seconds: int | None,
    expires_at: float | None,
    label: str | None = None,
    api: str | None = None,
    now: float | None = None,
) -> str:
    """Human-readable CLI/meter cache TTL line with live countdown."""
    state, value = _display_status(status, expires_at, now=now)
    meta = _ttl_metadata(label, api)
    meta_suffix = f" ({meta})" if meta else ""
    if state == "active":
        return f"Cache TTL: {value} tersisa{meta_suffix}"
    if state == "expired":
        return f"Cache TTL: 00:00 (habis -> cache miss){meta_suffix}"
    if state == "miss":
        return f"Cache TTL: cache miss{meta_suffix}"
    if state == "disabled":
        return "Cache TTL: nonaktif"
    return "Cache TTL: tidak diketahui"
