"""Provider/model-aware reasoning effort planning.

Canonical user-facing levels are ``none``, ``low``, ``medium``, ``high``,
``xhigh``, and ``max``.  Legacy config aliases ``minimal`` (mapped to ``low``)
and ``auto`` (provider default, no effort field) remain accepted.

Each provider/model combination exposes a :class:`ReasoningCapabilities`
object describing which canonical levels it accepts and how they are sent on
the wire.  :func:`plan_reasoning` turns a requested level into a
:class:`ReasoningPlan` with clamped effective level, wire fields, and
adaptation notes so unsupported requests never produce invalid provider
payloads.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

CANONICAL_LEVELS: tuple[str, ...] = (
    "none",
    "low",
    "medium",
    "high",
    "xhigh",
    "max",
)
_LEVEL_INDEX = {level: index for index, level in enumerate(CANONICAL_LEVELS)}
_LEGACY_ALIASES: dict[str, str | None] = {
    "minimal": "low",
    "auto": None,
}
CONFIG_EFFORT_VALUES: frozenset[str] = frozenset(CANONICAL_LEVELS) | frozenset(
    _LEGACY_ALIASES
)

__all__ = [
    "CANONICAL_LEVELS",
    "CONFIG_EFFORT_VALUES",
    "ReasoningCapabilities",
    "ReasoningPlan",
    "describe_plan",
    "normalize_requested",
    "plan_reasoning",
    "resolve_reasoning_capabilities",
    "wire_label",
]


@dataclass(frozen=True)
class ReasoningCapabilities:
    """Provider/model reasoning support and wire style."""

    family: str
    supported: tuple[str, ...]
    wire: str = "openai"  # "openai" -> reasoning_effort, "anthropic" -> output_config/thinking
    mapping: Mapping[str, str] = field(default_factory=dict)
    disable_only: bool = False
    thinking_disabled: bool = False
    adaptive_thinking: bool = False
    effort_field: bool = True
    note: str = ""


@dataclass(frozen=True)
class ReasoningPlan:
    """Result of adapting one requested reasoning level for a provider/model."""

    requested: str | None
    effective: str | None
    fields: Mapping[str, Any]
    supported: tuple[str, ...]
    family: str
    wire: str
    note: str = ""


def normalize_requested(value: str | None) -> str | None:
    """Return a canonical level, or ``None`` for provider default/auto."""
    if value is None:
        return None
    if not isinstance(value, str):
        raise ValueError(
            "effort harus berupa string; pilihan: "
            + ", ".join(CANONICAL_LEVELS)
        )
    key = value.strip().lower()
    if not key:
        return None
    if key in _LEGACY_ALIASES:
        return _LEGACY_ALIASES[key]
    if key in _LEVEL_INDEX:
        return key
    raise ValueError(
        f"effort tidak dikenal: {value!r}; pilihan: "
        + ", ".join(CANONICAL_LEVELS)
    )


def _ordered_levels(levels: set[str] | tuple[str, ...] | list[str]) -> tuple[str, ...]:
    present = set(levels)
    return tuple(level for level in CANONICAL_LEVELS if level in present)


def _passthrough_caps() -> ReasoningCapabilities:
    return ReasoningCapabilities(
        family="passthrough",
        supported=CANONICAL_LEVELS,
        wire="openai",
    )


def _unsupported_caps(family: str, note: str = "") -> ReasoningCapabilities:
    return ReasoningCapabilities(
        family=family,
        supported=(),
        wire="openai",
        effort_field=False,
        note=note,
    )


# --- OpenAI ---------------------------------------------------------------


def _openai_caps(model_id: str) -> ReasoningCapabilities:
    text = str(model_id or "").strip().lower()
    if text.startswith("openai/"):
        text = text.split("/", 1)[1]
    if not text:
        return _unsupported_caps("openai", "model OpenAI tidak dikenal")

    if text.startswith("o1-mini") or text.startswith("o1-preview"):
        return _unsupported_caps(
            "openai-non-reasoning",
            "model ini tidak menerima parameter reasoning_effort",
        )

    if re.match(r"^o\d+(?:$|[-._])", text):
        return ReasoningCapabilities(
            family="openai-o-series",
            supported=("low", "medium", "high"),
            wire="openai",
        )

    gpt5 = re.match(r"^gpt-5(?:[.-](\d+))?(?:$|[-._])", text)
    if gpt5 is not None:
        minor = int(gpt5.group(1)) if gpt5.group(1) else 0
        if minor >= 2:
            return ReasoningCapabilities(
                family="openai-gpt-5.2+",
                supported=("none", "low", "medium", "high", "xhigh"),
                wire="openai",
            )
        if minor == 1:
            return ReasoningCapabilities(
                family="openai-gpt-5.1",
                supported=("none", "low", "medium", "high"),
                wire="openai",
            )
        return ReasoningCapabilities(
            family="openai-gpt-5",
            supported=("low", "medium", "high"),
            wire="openai",
        )

    if re.match(r"^gpt-6(?:$|[-._])", text):
        return ReasoningCapabilities(
            family="openai-gpt-6",
            supported=("low", "medium", "high", "xhigh"),
            wire="openai",
        )

    return _unsupported_caps(
        "openai-non-reasoning",
        "model ini tidak menerima parameter reasoning_effort",
    )


# --- Anthropic ------------------------------------------------------------


_ANTHROPIC_FAMILIES = "fable|mythos|opus|sonnet|haiku"
_ANTHROPIC_FAMILY_FIRST_RE = re.compile(
    rf"(?:^|/)(?:claude-)?({_ANTHROPIC_FAMILIES})[-.](\d+)(?:[-.](\d))?(?=-|$|@|:|\[)"
)
_ANTHROPIC_VERSION_FIRST_RE = re.compile(
    rf"(?:^|/)claude-(\d+)(?:[-.](\d))?-(?P<family>{_ANTHROPIC_FAMILIES})(?=-|$|@|:|\[)"
)
_ANTHROPIC_LEGACY_RE = re.compile(
    r"(?:^|/)claude-(\d+)(?:[-.](\d))?(?:$|[-@:\[])"
)


def _parse_anthropic_model(model_id: str) -> tuple[str | None, tuple[int, int] | None]:
    text = str(model_id or "").strip().lower()
    match = _ANTHROPIC_FAMILY_FIRST_RE.search(text)
    if match is not None:
        family = match.group(1)
        major = int(match.group(2))
        minor = int(match.group(3)) if match.group(3) else 0
        return family, (major, minor)
    match = _ANTHROPIC_VERSION_FIRST_RE.search(text)
    if match is not None:
        major = int(match.group(1))
        minor = int(match.group(2)) if match.group(2) else 0
        return match.group("family"), (major, minor)
    match = _ANTHROPIC_LEGACY_RE.search(text)
    if match is not None:
        major = int(match.group(1))
        minor = int(match.group(2)) if match.group(2) else 0
        return "claude", (major, minor)
    return None, None


def _anthropic_label(family: str, version: tuple[int, int]) -> str:
    major, minor = version
    suffix = f"{major}.{minor}" if minor else f"{major}"
    return f"anthropic-{family}-{suffix}"


def _anthropic_generic_caps() -> ReasoningCapabilities:
    return ReasoningCapabilities(
        family="anthropic-generic",
        supported=("low", "medium", "high"),
        wire="anthropic",
        mapping={"none": "low", "xhigh": "high", "max": "high"},
        effort_field=True,
    )


def _anthropic_caps(model_id: str) -> ReasoningCapabilities:
    family, version = _parse_anthropic_model(model_id)
    if family is None or version is None:
        text = str(model_id or "").strip().lower()
        # ``output_config.effort`` is an Anthropic Claude wire field.  Sending
        # it to non-Claude models behind an Anthropic-compatible endpoint
        # (e.g. an Anthropic protocol adapter for GLM/DeepSeek) can break
        # provider-side prompt caching or be rejected.  Only Claude-like model
        # ids keep the generic effort mapping; everything else sends nothing.
        if "claude" in text:
            return _anthropic_generic_caps()
        return _unsupported_caps(
            "anthropic-non-claude",
            "model non-Claude di endpoint Anthropic tidak menerima "
            "output_config/thinking; field reasoning tidak dikirim",
        )

    label = _anthropic_label(family, version)
    if version < (3, 7):
        return ReasoningCapabilities(
            family=label,
            supported=(),
            wire="anthropic",
            effort_field=False,
            note="model Claude ini tidak mendukung pengaturan effort/thinking",
        )
    if version < (4, 6):
        return ReasoningCapabilities(
            family=label,
            supported=("none",),
            wire="anthropic",
            disable_only=True,
            thinking_disabled=True,
            effort_field=False,
            note=(
                "model Claude ini hanya mendukung menonaktifkan thinking "
                "(none); effort tidak dapat diatur"
            ),
        )

    if version >= (4, 7):
        positives: tuple[str, ...] = ("low", "medium", "high", "xhigh", "max")
    else:  # 4.6
        positives = ("low", "medium", "high", "max")

    always_on = (
        family in ("fable", "mythos")
        or (family == "opus" and version >= (5, 5))
        or (family == "sonnet" and version >= (5, 5))
    )
    adaptive = (
        (family == "opus" and (4, 6) <= version <= (4, 8))
        or (family == "sonnet" and version == (4, 6))
    )

    if always_on:
        return ReasoningCapabilities(
            family=label,
            supported=positives,
            wire="anthropic",
            mapping={"none": "low"},
            thinking_disabled=False,
            adaptive_thinking=False,
            effort_field=True,
        )
    return ReasoningCapabilities(
        family=label,
        supported=_ordered_levels(("none",) + positives),
        wire="anthropic",
        thinking_disabled=True,
        adaptive_thinking=adaptive,
        effort_field=True,
    )


# --- Gemini ---------------------------------------------------------------


def _gemini_caps(model_id: str) -> ReasoningCapabilities:
    text = str(model_id or "").strip().lower()
    if text.startswith("google/"):
        text = text.split("/", 1)[1]
    if text.startswith("models/"):
        text = text.split("/", 1)[1]
    norm = text.replace(".", "-").replace("_", "-")
    if not norm or "gemma" in norm:
        return _unsupported_caps("gemini", "model ini tidak mendukung reasoning_effort")

    if "gemini-2-5-pro" in norm:
        return ReasoningCapabilities(
            family="gemini-2.5-pro",
            supported=("low", "medium", "high"),
            wire="openai",
        )
    if "gemini-2-5" in norm:
        return ReasoningCapabilities(
            family="gemini-2.5-flash",
            supported=("none", "low", "medium", "high"),
            wire="openai",
        )

    if "gemini-3" in norm:
        if re.search(r"gemini-3(?:-\d+)?-pro(?:$|-)", norm):
            return ReasoningCapabilities(
                family="gemini-3-pro",
                supported=("low", "high"),
                wire="openai",
                mapping={"medium": "high"},
            )
        return ReasoningCapabilities(
            family="gemini-3",
            supported=("low", "medium", "high"),
            wire="openai",
        )

    if "gemini-4" in norm or "gemini-helium" in norm:
        supports_xhigh = any(
            token in norm for token in ("neon", "hydrogen", "helium")
        )
        supported = (
            ("low", "medium", "high", "xhigh")
            if supports_xhigh
            else ("low", "medium", "high")
        )
        return ReasoningCapabilities(
            family="gemini-4",
            supported=supported,
            wire="openai",
        )

    version = re.search(r"gemini-(\d+)", norm)
    if version is not None and int(version.group(1)) < 2:
        return _unsupported_caps(
            "gemini-legacy", "model Gemini ini tidak mendukung reasoning_effort"
        )
    if version is not None and int(version.group(1)) == 2:
        # 2.0 and older 2.x do not expose OpenAI reasoning_effort reliably.
        return _unsupported_caps(
            "gemini-legacy", "model Gemini ini tidak mendukung reasoning_effort"
        )
    # Future/unknown Gemini families: conservative modern thinking levels.
    return ReasoningCapabilities(
        family="gemini-generic",
        supported=("low", "medium", "high"),
        wire="openai",
    )


# --- DeepSeek -------------------------------------------------------------


def _deepseek_caps(model_id: str, *, anthropic_wire: bool) -> ReasoningCapabilities:
    if anthropic_wire:
        return ReasoningCapabilities(
            family="deepseek-anthropic",
            supported=("low", "high", "max"),
            wire="anthropic",
            mapping={"none": "low", "medium": "high", "xhigh": "high"},
            effort_field=True,
        )
    return ReasoningCapabilities(
        family="deepseek",
        supported=("none", "low", "high", "max"),
        wire="openai",
        mapping={"medium": "high", "xhigh": "high"},
    )


# --- Groq -----------------------------------------------------------------


def _groq_caps(model_id: str) -> ReasoningCapabilities:
    text = str(model_id or "").strip().lower()
    if "gpt-oss" in text:
        return ReasoningCapabilities(
            family="groq-gpt-oss",
            supported=("low", "medium", "high"),
            wire="openai",
        )
    if "qwen" in text or "qwq" in text:
        return ReasoningCapabilities(
            family="groq-qwen",
            supported=("none", "low", "medium", "high"),
            wire="openai",
        )
    if (
        any(
            token in text
            for token in ("deepseek", "kimi", "reasoning", "thinking", "sonar")
        )
        or re.search(r"(?:^|[-/])r1(?:$|[-/])", text)
    ):
        return ReasoningCapabilities(
            family="groq-reasoning",
            supported=("low", "medium", "high"),
            wire="openai",
        )
    return _unsupported_caps(
        "groq-non-reasoning",
        "model Groq ini tidak mendukung parameter reasoning_effort",
    )


# --- Mistral --------------------------------------------------------------


def _mistral_caps(model_id: str) -> ReasoningCapabilities:
    text = str(model_id or "").strip().lower()
    is_magistral = "magistral" in text
    is_large4 = bool(
        re.search(r"(?:^|[-/])large[-.]?4(?=$|[-.])", text)
        or "mistral-large-latest" in text
    )
    if is_magistral or is_large4:
        return ReasoningCapabilities(
            family="mistral-reasoning",
            supported=("low", "medium", "high"),
            wire="openai",
        )
    return _unsupported_caps(
        "mistral-non-reasoning",
        "model Mistral ini tidak mendukung parameter reasoning_effort",
    )


# --- Ollama ---------------------------------------------------------------


def _ollama_caps(model_id: str) -> ReasoningCapabilities:
    text = str(model_id or "").strip().lower()
    if "gpt-oss" in text:
        return ReasoningCapabilities(
            family="ollama-gpt-oss",
            supported=("low", "medium", "high"),
            wire="openai",
        )
    return ReasoningCapabilities(
        family="ollama",
        supported=("none", "low", "medium", "high", "max"),
        wire="openai",
        mapping={"xhigh": "max"},
    )


# --- OpenRouter & wire coercion ------------------------------------------


def _coerce_anthropic_to_openai(
    caps: ReasoningCapabilities,
) -> ReasoningCapabilities:
    if caps.disable_only:
        return _unsupported_caps(
            caps.family,
            caps.note or "model ini tidak mendukung effort via reasoning_effort",
        )
    supported = tuple(level for level in caps.supported if level != "none")
    if not supported:
        return _unsupported_caps(caps.family, caps.note)
    mapping = dict(caps.mapping)
    if "none" in caps.supported or "none" not in mapping:
        mapping["none"] = "low"
    return ReasoningCapabilities(
        family=caps.family,
        supported=supported,
        wire="openai",
        mapping=mapping,
        effort_field=True,
        note=caps.note,
    )


def _coerce_openai_to_anthropic(
    caps: ReasoningCapabilities,
) -> ReasoningCapabilities:
    supported = tuple(level for level in caps.supported if level != "none")
    if not supported:
        return ReasoningCapabilities(
            family=caps.family,
            supported=(),
            wire="anthropic",
            effort_field=False,
            note=caps.note,
        )
    mapping = dict(caps.mapping)
    if "none" in caps.supported:
        mapping["none"] = "low"
    return ReasoningCapabilities(
        family=caps.family,
        supported=supported,
        wire="anthropic",
        mapping=mapping,
        thinking_disabled=False,
        adaptive_thinking=False,
        effort_field=True,
        note=caps.note,
    )


def _openrouter_caps(model_id: str) -> ReasoningCapabilities:
    text = str(model_id or "").strip()
    if "/" not in text:
        return _passthrough_caps()
    prefix, rest = text.split("/", 1)
    prefix = prefix.strip().lower()
    rest = rest.strip()
    if not rest:
        return _passthrough_caps()
    if prefix == "openai":
        base = _openai_caps(rest)
    elif prefix == "anthropic":
        base = _coerce_anthropic_to_openai(_anthropic_caps(rest))
    elif prefix == "google":
        base = _gemini_caps(rest)
    elif prefix == "deepseek":
        base = _deepseek_caps(rest, anthropic_wire=False)
    elif prefix in ("mistralai", "mistral"):
        base = _mistral_caps(rest)
    else:
        base = _passthrough_caps()
    if base.wire != "openai":
        base = _coerce_anthropic_to_openai(base)
    if base.family == "passthrough":
        return base
    return ReasoningCapabilities(
        family=f"openrouter:{base.family}",
        supported=base.supported,
        wire="openai",
        mapping=base.mapping,
        disable_only=base.disable_only,
        thinking_disabled=base.thinking_disabled,
        adaptive_thinking=base.adaptive_thinking,
        effort_field=base.effort_field,
        note=base.note,
    )


def resolve_reasoning_capabilities(
    *,
    provider_preset: str | None,
    model_id: str,
    protocol: str = "openai-compatible",
    legacy_gateway: bool = False,
) -> ReasoningCapabilities:
    """Resolve reasoning capabilities from provider preset + model id."""
    preset = str(provider_preset or "").strip().lower() or None
    proto = str(protocol or "openai-compatible").strip().lower()
    model = str(model_id or "").strip()

    if preset == "openrouter":
        caps = _openrouter_caps(model)
    elif legacy_gateway or preset in (None, "", "9router", "custom"):
        if proto == "anthropic" and not legacy_gateway:
            # Unknown/custom provider using the Anthropic wire protocol:
            # inspect the model id so non-Claude models never receive
            # Anthropic-only ``output_config``/``thinking`` fields.
            caps = _anthropic_caps(model)
        else:
            caps = _passthrough_caps()
    elif preset == "openai":
        caps = _openai_caps(model)
    elif preset == "anthropic":
        caps = _anthropic_caps(model)
    elif preset == "gemini":
        caps = _gemini_caps(model)
    elif preset == "deepseek":
        caps = _deepseek_caps(model, anthropic_wire=(proto == "anthropic"))
    elif preset == "groq":
        caps = _groq_caps(model)
    elif preset == "mistral":
        caps = _mistral_caps(model)
    elif preset == "ollama":
        caps = _ollama_caps(model)
    else:
        caps = _passthrough_caps()

    if proto == "anthropic" and caps.wire != "anthropic":
        caps = _coerce_openai_to_anthropic(caps)
    elif proto != "anthropic" and caps.wire == "anthropic":
        caps = _coerce_anthropic_to_openai(caps)
    return caps


# --- Planning -------------------------------------------------------------


def _effective_level(
    requested: str, caps: ReasoningCapabilities
) -> str | None:
    if caps.disable_only:
        return "none" if requested == "none" else None
    if not caps.supported:
        return None
    if requested in caps.mapping:
        mapped = caps.mapping[requested]
        if mapped in caps.supported:
            return mapped
    if requested in caps.supported:
        return requested
    index = _LEVEL_INDEX[requested]

    def sort_key(level: str) -> tuple[int, int]:
        distance = abs(_LEVEL_INDEX[level] - index)
        # Prefer the lower level on ties (e.g. Anthropic 4.6 xhigh -> high).
        tie = 0 if _LEVEL_INDEX[level] < index else 1
        return distance, tie

    return min(caps.supported, key=sort_key)


def _wire_fields(effective: str, caps: ReasoningCapabilities) -> dict[str, Any]:
    if caps.wire == "openai":
        return {"reasoning_effort": effective}
    if effective == "none":
        if caps.thinking_disabled:
            return {"thinking": {"type": "disabled"}}
        return {}
    fields: dict[str, Any] = {}
    if caps.effort_field:
        fields["output_config"] = {"effort": effective}
    if caps.adaptive_thinking:
        fields["thinking"] = {"type": "adaptive"}
    return fields


def plan_reasoning(
    requested_value: str | None,
    caps: ReasoningCapabilities,
    *,
    model_id: str | None = None,
) -> ReasoningPlan:
    """Adapt a requested effort level to provider/model capabilities."""
    del model_id  # kept in signature for descriptive call sites/tests
    raw_key = (
        requested_value.strip().lower()
        if isinstance(requested_value, str)
        else requested_value
    )
    requested = normalize_requested(requested_value)
    notes: list[str] = []
    if raw_key == "minimal":
        notes.append("minimal dinormalisasi ke low")

    if requested is None:
        return ReasoningPlan(
            requested=None,
            effective=None,
            fields={},
            supported=caps.supported,
            family=caps.family,
            wire=caps.wire,
            note="; ".join(notes),
        )

    effective = _effective_level(requested, caps)
    if caps.note:
        notes.append(caps.note)
    if effective is None:
        if caps.disable_only:
            notes.append(
                "model hanya mendukung menonaktifkan thinking (none); "
                "effort diabaikan"
            )
        elif not caps.supported:
            notes.append(
                "model tidak mendukung pengaturan effort; field reasoning "
                "tidak dikirim"
            )
        else:
            notes.append("effort tidak dapat dipetakan ke model ini")
        fields: dict[str, Any] = {}
    else:
        if effective != requested:
            notes.append(
                f"{requested} tidak didukung model ini; disesuaikan ke {effective}"
            )
        fields = _wire_fields(effective, caps)
    return ReasoningPlan(
        requested=requested,
        effective=effective,
        fields=fields,
        supported=caps.supported,
        family=caps.family,
        wire=caps.wire,
        note="; ".join(dict.fromkeys(note for note in notes if note)),
    )


def wire_label(plan: ReasoningPlan) -> str:
    """Return a compact human-readable wire field summary."""
    if not plan.fields:
        return "-"
    parts: list[str] = []
    for key, value in plan.fields.items():
        if isinstance(value, Mapping):
            for subkey, subvalue in value.items():
                parts.append(f"{key}.{subkey}={subvalue}")
        else:
            parts.append(f"{key}={value}")
    return ", ".join(parts)


def describe_plan(plan: ReasoningPlan) -> str:
    """Return one-line requested/effective/wire/supported summary."""
    requested = plan.requested or "default"
    effective = plan.effective or "-"
    supported = ", ".join(plan.supported) if plan.supported else "-"
    line = (
        f"requested={requested} effective={effective} "
        f"wire={wire_label(plan)} supported={supported}"
    )
    if plan.note:
        line += f" ({plan.note})"
    return line
