"""Thinking/effort level auto-detection for the Delta Cockpit TUI.

Pure Python helper (no Textual dependency) that resolves which reasoning
levels the active provider/model supports, where that information came from
(explicit provider/config metadata or a safe ``(auto)`` fallback based on the
model family/provider preset), and the effective wire mapping.

Precedence:

1. Explicit metadata from the active model binding, provider config (including
   ``supported_effort``/``reasoning_effort`` lists), the provider ``/models``
   response cache, or session/client metadata caches.
2. The repository's internal capability registry
   (:func:`delta_harness.reasoning.resolve_reasoning_capabilities`), used as a
   safe fallback based on model family/provider preset and marked ``auto``.
3. If the model supports no reasoning levels, the UI is disabled/``off`` and
   no ``reasoning_effort`` field is sent on the wire.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Mapping, Sequence
from typing import Any

from delta_harness import reasoning

__all__ = [
    "ThinkingState",
    "extract_explicit_levels",
    "nearest_supported_level",
    "resolve_thinking_state",
]

_METADATA_KEYS: tuple[str, ...] = (
    "supported_effort",
    "supported_efforts",
    "supported_reasoning_efforts",
    "supported_reasoning_levels",
    "supported_levels",
    "reasoning_levels",
    "reasoning_efforts",
    "reasoning_effort_levels",
    "effort_levels",
    "efforts",
    "levels",
)
_NESTED_KEYS: tuple[str, ...] = (
    "capabilities",
    "reasoning",
    "metadata",
    "model_metadata",
    "models_metadata",
    "model_capabilities",
    "reasoning_metadata",
)
_MAPPING_KEYS: tuple[str, ...] = (
    "models",
    "model_metadata",
    "models_metadata",
    "model_capabilities",
    "reasoning_metadata",
)


@dataclasses.dataclass(frozen=True)
class ThinkingState:
    lane: str
    provider: str
    model_id: str
    levels: tuple[str, ...]
    supported: tuple[str, ...]
    requested: str | None
    effective: str | None
    display: str
    auto: bool
    source: str
    family: str
    note: str
    enabled: bool
    wire_fields: Mapping[str, Any]
    wire_label: str
    wire_effort: str | None

    def as_dict(self) -> dict[str, Any]:
        return {
            "lane": self.lane,
            "provider": self.provider,
            "model_id": self.model_id,
            "levels": list(self.levels),
            "supported": list(self.supported),
            "requested": self.requested,
            "effective": self.effective,
            "display": self.display,
            "auto": self.auto,
            "source": self.source,
            "family": self.family,
            "note": self.note,
            "enabled": self.enabled,
            "wire_fields": dict(self.wire_fields),
            "wire_label": self.wire_label,
            "wire_effort": self.wire_effort,
        }


def _parse_level_tokens(value: Any) -> tuple[str, ...] | None:
    """Parse an explicit effort list into canonical levels (or ``None``)."""
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, Mapping):
        for key in _METADATA_KEYS:
            if key in value:
                parsed = _parse_level_tokens(value.get(key))
                if parsed is not None:
                    return parsed
        if "reasoning_effort" in value:
            raw = value.get("reasoning_effort")
            # Scalar strings are the selected default, not an explicit list.
            if not isinstance(raw, str):
                parsed = _parse_level_tokens(raw)
                if parsed is not None:
                    return parsed
        for key in _NESTED_KEYS:
            if key in value:
                parsed = _parse_level_tokens(value.get(key))
                if parsed is not None:
                    return parsed
        return None
    tokens: list[str] = []
    if isinstance(value, str):
        text = value.strip()
        if not text:
            return None
        low = text.lower()
        if low in {"auto", "default", "provider-default"}:
            return None
        if any(sep in text for sep in (",", "|", ";", " ", "\t", "\n")):
            tokens = [
                part.strip()
                for part in text.replace(",", " ").replace("|", " ").replace(";", " ").split()
                if part.strip()
            ]
        else:
            tokens = [text]
    elif isinstance(value, Sequence):
        for item in value:
            if isinstance(item, str) and item.strip():
                tokens.append(item.strip())
            elif isinstance(item, Mapping):
                parsed = _parse_level_tokens(item)
                if parsed is not None:
                    return parsed
    else:
        return None
    found: set[str] = set()
    for token in tokens:
        try:
            normalized = reasoning.normalize_requested(token)
        except ValueError:
            continue
        if normalized is not None:
            found.add(normalized)
    if not found:
        return None
    ordered = tuple(level for level in reasoning.CANONICAL_LEVELS if level in found)
    return ordered or None


def _model_candidates(provider: str, model_id: str) -> tuple[str, ...]:
    model = str(model_id or "").strip()
    prov = str(provider or "").strip()
    values: list[str] = []
    if model:
        values.extend([model, model.lower()])
        if "/" in model:
            values.append(model.split("/", 1)[1].lower())
    if prov and model:
        values.extend(
            [
                f"{prov}:{model}",
                f"{prov}/{model}",
                f"{prov}:{model}".lower(),
                f"{prov}/{model}".lower(),
            ]
        )
    seen: set[str] = set()
    ordered: list[str] = []
    for value in values:
        if value and value not in seen:
            seen.add(value)
            ordered.append(value)
    return tuple(ordered)


def _lookup_in_mapping(
    mapping: Any, provider: str, model_id: str
) -> tuple[str, ...] | None:
    if not isinstance(mapping, Mapping):
        return _parse_level_tokens(mapping)
    # The mapping itself may be the metadata dict for this model.
    direct = _parse_level_tokens(mapping)
    if direct is not None:
        return direct
    for key in _model_candidates(provider, model_id):
        if key in mapping:
            parsed = _parse_level_tokens(mapping.get(key))
            if parsed is not None:
                return parsed
    # Case-insensitive key match.
    lowered = {str(key).lower(): value for key, value in mapping.items()}
    for key in _model_candidates(provider, model_id):
        if key.lower() in lowered:
            parsed = _parse_level_tokens(lowered[key.lower()])
            if parsed is not None:
                return parsed
    # ``models`` may be a list of model objects with ``id`` fields.
    for list_key in ("models", "data", "items"):
        items = mapping.get(list_key)
        if isinstance(items, Sequence) and not isinstance(items, (str, bytes)):
            for item in items:
                if not isinstance(item, Mapping):
                    continue
                item_id = str(
                    item.get("id") or item.get("model") or item.get("name") or ""
                ).strip()
                if item_id and item_id.lower() in {
                    candidate.lower() for candidate in _model_candidates(provider, model_id)
                }:
                    parsed = _parse_level_tokens(item)
                    if parsed is not None:
                        return parsed
    return None


def extract_explicit_levels(
    *,
    session: Any,
    binding: Any,
    provider: str,
    model_id: str,
    provider_key: str = "",
    base_url: str = "",
) -> tuple[str, ...] | None:
    """Return an explicit supported-level list from config/provider metadata."""
    lane = str(getattr(binding, "role", "") or getattr(session, "lane", "") or "")
    config = getattr(session, "config", None)
    if not isinstance(config, Mapping):
        config = {}

    # 1. Binding/config for the active role/lane.
    models_cfg = config.get("models")
    role_cfgs: list[Any] = []
    if isinstance(models_cfg, Mapping):
        for name in dict.fromkeys(
            [str(getattr(session, "lane", "") or ""), lane, provider_key]
        ):
            if name and name in models_cfg:
                role_cfgs.append(models_cfg.get(name))
    # Binding attributes (useful for custom/synthetic bindings in tests).
    for attr in ("supported_effort", "supported_efforts", "reasoning_levels",
                 "effort_levels", "model_metadata", "capabilities", "metadata"):
        value = getattr(binding, attr, None)
        if value is not None:
            parsed = _parse_level_tokens(value)
            if parsed is not None:
                return parsed
    for cfg in role_cfgs:
        if not isinstance(cfg, Mapping):
            continue
        parsed = _parse_level_tokens(
            {key: cfg.get(key) for key in cfg if key in _METADATA_KEYS or key in _NESTED_KEYS or key == "reasoning_effort"}
        )
        if parsed is not None:
            return parsed
        for key in _MAPPING_KEYS:
            if key in cfg:
                parsed = _lookup_in_mapping(cfg.get(key), provider, model_id)
                if parsed is not None:
                    return parsed

    # 2. Provider entry config.
    providers = config.get("providers")
    if provider_key and isinstance(providers, Mapping):
        entry = providers.get(provider_key)
        if isinstance(entry, Mapping):
            parsed = _parse_level_tokens(
                {key: entry.get(key) for key in entry if key in _METADATA_KEYS or key in _NESTED_KEYS or key == "reasoning_effort"}
            )
            if parsed is not None:
                return parsed
            for key in _MAPPING_KEYS:
                if key in entry:
                    parsed = _lookup_in_mapping(entry.get(key), provider, model_id)
                    if parsed is not None:
                        return parsed

    # 3. Top-level config metadata maps.
    for key in ("model_metadata", "models_metadata", "model_capabilities",
                "reasoning_metadata", "reasoning_capabilities", "capabilities"):
        if key in config:
            parsed = _lookup_in_mapping(config.get(key), provider, model_id)
            if parsed is not None:
                return parsed

    # 4. Session/client metadata caches.
    for holder in (session, getattr(session, "client", None)):
        if holder is None:
            continue
        for attr in ("model_capabilities_for", "reasoning_metadata_for",
                     "model_metadata_for"):
            fn = getattr(holder, attr, None)
            if callable(fn):
                try:
                    parsed = _parse_level_tokens(fn(model_id))
                except TypeError:
                    try:
                        parsed = _parse_level_tokens(fn(provider, model_id))
                    except Exception:
                        parsed = None
                except Exception:
                    parsed = None
                if parsed is not None:
                    return parsed
        for attr in ("model_metadata", "models_metadata", "model_capabilities",
                     "provider_model_metadata", "thinking_metadata",
                     "last_models_payload"):
            value = getattr(holder, attr, None)
            if value is not None:
                parsed = _lookup_in_mapping(value, provider, model_id)
                if parsed is not None:
                    return parsed

    # 5. Cached provider /models response metadata from onboarding.
    try:
        from delta_harness import onboarding as onboarding_mod

        lookup_meta = getattr(onboarding_mod, "provider_model_metadata", None)
        if callable(lookup_meta):
            payload = lookup_meta(provider_key or provider, base_url)
            parsed = _lookup_in_mapping(payload, provider, model_id)
            if parsed is not None:
                return parsed
    except Exception:
        pass
    return None


def _base_capabilities(session: Any, binding: Any) -> reasoning.ReasoningCapabilities:
    client = getattr(session, "client", None)
    getter = getattr(client, "reasoning_capabilities_for_binding", None)
    if callable(getter):
        try:
            caps = getter(binding)
            if isinstance(caps, reasoning.ReasoningCapabilities):
                return caps
        except Exception:
            pass
    config = getattr(session, "config", None)
    provider_key = str(
        getattr(binding, "provider_key", "")
        or getattr(binding, "provider", "")
        or ""
    ).strip()
    spec = None
    try:
        from delta_harness.providers import resolve_provider

        spec = resolve_provider(config if isinstance(config, Mapping) else None, provider_key or None)
    except Exception:
        spec = None
    preset = getattr(spec, "preset", None) if spec is not None else None
    protocol = (
        getattr(spec, "protocol", None)
        if spec is not None
        else getattr(binding, "protocol", "openai-compatible")
    ) or "openai-compatible"
    legacy = bool(getattr(spec, "legacy_gateway", False)) if spec is not None else False
    if spec is None and isinstance(config, Mapping):
        providers = config.get("providers")
        legacy = not (isinstance(providers, Mapping) and bool(providers))
    return reasoning.resolve_reasoning_capabilities(
        provider_preset=preset,
        model_id=str(getattr(binding, "model_id", "") or ""),
        protocol=str(protocol),
        legacy_gateway=legacy,
    )


def _with_explicit_levels(
    base: reasoning.ReasoningCapabilities,
    levels: tuple[str, ...],
    protocol: str = "",
) -> reasoning.ReasoningCapabilities:
    wire = base.wire
    if str(protocol or "").strip().lower() == "anthropic":
        wire = "anthropic"
    mapping = {
        key: value
        for key, value in dict(base.mapping).items()
        if key in levels and value in levels
    }
    return reasoning.ReasoningCapabilities(
        family=f"{base.family}+explicit",
        supported=tuple(level for level in reasoning.CANONICAL_LEVELS if level in levels),
        wire=wire,
        mapping=mapping,
        disable_only=False,
        thinking_disabled=base.thinking_disabled,
        adaptive_thinking=base.adaptive_thinking,
        effort_field=True,
        note=base.note,
    )


def nearest_supported_level(
    level: str | None, supported: Sequence[str], caps: reasoning.ReasoningCapabilities | None = None
) -> str | None:
    """Return *level* if supported, else the nearest supported level."""
    supported_tuple = tuple(
        item for item in reasoning.CANONICAL_LEVELS if item in set(supported)
    )
    if not supported_tuple:
        return None
    if level is None:
        return supported_tuple[0]
    try:
        requested = reasoning.normalize_requested(level)
    except ValueError:
        requested = None
    if requested is None:
        return supported_tuple[0]
    if caps is not None:
        try:
            plan = reasoning.plan_reasoning(requested, caps)
            if plan.effective in supported_tuple:
                return plan.effective
        except Exception:
            pass
    if requested in supported_tuple:
        return requested
    index = reasoning.CANONICAL_LEVELS.index(requested)

    def key(candidate: str) -> tuple[int, int]:
        candidate_index = reasoning.CANONICAL_LEVELS.index(candidate)
        return (
            abs(candidate_index - index),
            0 if candidate_index < index else 1,
        )

    return min(supported_tuple, key=key)


def resolve_thinking_state(session: Any, binding: Any | None = None) -> ThinkingState:
    """Resolve the active thinking-level state for *session*."""
    binding = binding if binding is not None else getattr(session, "binding", None)
    lane = str(getattr(session, "lane", "") or "executor")
    provider_key = str(
        getattr(binding, "provider_key", "")
        or getattr(binding, "provider", "")
        or ""
    ).strip()
    provider_label = str(getattr(binding, "provider", "") or provider_key or "unknown")
    model_id = str(getattr(binding, "model_id", "") or "")
    protocol = str(getattr(binding, "protocol", "") or "")
    base_url = str(getattr(binding, "base_url", "") or "")

    base = _base_capabilities(session, binding)
    explicit = extract_explicit_levels(
        session=session,
        binding=binding,
        provider=provider_label,
        model_id=model_id,
        provider_key=provider_key,
        base_url=base_url,
    )
    if explicit is not None:
        caps = _with_explicit_levels(base, explicit, protocol)
        auto = False
        source = "provider"
    else:
        caps = base
        auto = True
        if base.family == "passthrough":
            source = "preset"
        elif base.supported:
            source = "family"
        else:
            source = "unsupported"

    supported = tuple(
        level for level in reasoning.CANONICAL_LEVELS if level in set(caps.supported)
    )
    levels = supported
    reasoning_supported = bool(supported) and caps.effort_field

    try:
        requested = reasoning.normalize_requested(
            getattr(binding, "reasoning_effort", None)
        )
    except ValueError:
        requested = None

    if not reasoning_supported:
        effective = None
        display = "off"
        fields: Mapping[str, Any] = {}
        wire = "-"
        note = caps.note or "model does not support reasoning effort"
    else:
        plan = reasoning.plan_reasoning(requested, caps, model_id=model_id)
        effective = plan.effective
        if requested is None:
            display = "auto"
        else:
            display = effective or "auto"
        fields = dict(plan.fields)
        wire = reasoning.wire_label(plan)
        note = plan.note or caps.note
        if requested is not None and effective is not None and effective != requested:
            note = (note + "; " if note else "") + f"downgraded {requested} -> {effective}"

    wire_effort: str | None = None
    if reasoning_supported and effective is not None:
        if isinstance(fields, Mapping) and "reasoning_effort" in fields:
            wire_effort = str(fields.get("reasoning_effort") or effective)
        else:
            wire_effort = effective

    return ThinkingState(
        lane=lane,
        provider=provider_label,
        model_id=model_id,
        levels=levels,
        supported=supported,
        requested=requested,
        effective=effective,
        display=display,
        auto=bool(auto),
        source=source,
        family=str(caps.family or ""),
        note=str(note or ""),
        enabled=bool(reasoning_supported),
        wire_fields=fields,
        wire_label=wire,
        wire_effort=wire_effort,
    )


def clamp_requested_level(
    session: Any,
    binding: Any | None,
    *,
    preferred: str | None = None,
    caps: reasoning.ReasoningCapabilities | None = None,
) -> str | None:
    """Return the nearest supported level for *preferred* (or current config)."""
    del binding
    state = resolve_thinking_state(session)
    if not state.enabled or not state.supported:
        return None
    target = preferred if preferred is not None else state.requested
    if target is None:
        return state.effective
    return nearest_supported_level(target, state.supported, caps)
