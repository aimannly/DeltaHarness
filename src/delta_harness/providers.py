"""Provider presets, protocol resolution and model-binding helpers (v0.5 A2/A3).

Two wire protocols are supported:

* ``openai-compatible`` — ``POST {base_url}/chat/completions`` with Bearer auth.
* ``anthropic`` — native ``POST {base_url}/v1/messages`` (``x-api-key`` +
  ``anthropic-version``) with prompt caching via ``cache_control``.

Preset endpoints/formats were checked against official documentation:

* 9Router: local OpenAI-compatible endpoint ``http://localhost:20128/v1``.
* OpenAI: ``https://api.openai.com/v1/chat/completions`` (Bearer).
* Anthropic: ``https://api.anthropic.com/v1/messages`` (``x-api-key``,
  ``anthropic-version``, usage ``cache_read_input_tokens`` /
  ``cache_creation_input_tokens``).
* Gemini OpenAI compatibility:
  ``https://generativelanguage.googleapis.com/v1beta/openai/chat/completions``.
* OpenRouter: ``https://openrouter.ai/api/v1/chat/completions``.
* DeepSeek: ``https://api.deepseek.com/chat/completions`` with
  ``prompt_cache_hit_tokens`` / ``prompt_cache_miss_tokens``.
* Groq: ``https://api.groq.com/openai/v1/chat/completions``.
* Mistral: ``https://api.mistral.ai/v1/chat/completions``.
* Ollama local: ``http://localhost:11434/v1/chat/completions``.
"""

from __future__ import annotations

import math
import ipaddress
import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any
from urllib.parse import urlparse

from delta_harness import cache_ttl
from delta_harness.config import ConfigError, validate_url

__all__ = [
    "PROVIDER_PRESETS",
    "ProviderPreset",
    "ProviderSpec",
    "all_binding_options",
    "binding_provider_name",
    "configured_key_env_names",
    "host_matches_allowlist",
    "is_official_or_local_host",
    "normalize_allowlist_entries",
    "provider_base_url",
    "resolve_all_bindings",
    "resolve_provider",
    "resolve_provider_preset",
    "validate_providers_config",
    "web_network_allowlist",
]

ANTHROPIC_DEFAULT_VERSION = "2023-06-01"
NINE_ROUTER_DEFAULT_BUFFER = 2000
_API_KEY_REF_ENV_RE = re.compile(r"^\{env:([A-Za-z_][A-Za-z0-9_]*)\}$")
_API_KEY_REF_AUTH_RE = re.compile(r"^\{auth:([A-Za-z0-9_.-]+)\}$")


@dataclass(frozen=True)
class ProviderPreset:
    name: str
    label: str
    protocol: str
    base_url: str | None
    api_key_default: str | None
    official_hosts: tuple[str, ...] = ()
    prompt_buffer_tokens: int = 0
    gateway_version: str | None = None
    docs_url: str = ""


PROVIDER_PRESETS: dict[str, ProviderPreset] = {
    "9router": ProviderPreset(
        name="9router",
        label="9Router",
        protocol="openai-compatible",
        base_url="http://localhost:20128/v1",
        api_key_default="{env:NINE_ROUTER_API_KEY}",
        official_hosts=("localhost", "127.0.0.1", "::1"),
        prompt_buffer_tokens=NINE_ROUTER_DEFAULT_BUFFER,
        gateway_version="0.6.3",
    ),
    "openai": ProviderPreset(
        name="openai",
        label="OpenAI",
        protocol="openai-compatible",
        base_url="https://api.openai.com/v1",
        api_key_default="{env:OPENAI_API_KEY}",
        official_hosts=("api.openai.com",),
    ),
    "anthropic": ProviderPreset(
        name="anthropic",
        label="Anthropic",
        protocol="anthropic",
        base_url="https://api.anthropic.com",
        api_key_default="{env:ANTHROPIC_API_KEY}",
        official_hosts=("api.anthropic.com",),
    ),
    "gemini": ProviderPreset(
        name="gemini",
        label="Gemini",
        protocol="openai-compatible",
        base_url="https://generativelanguage.googleapis.com/v1beta/openai",
        api_key_default="{env:GEMINI_API_KEY}",
        official_hosts=("generativelanguage.googleapis.com",),
    ),
    "openrouter": ProviderPreset(
        name="openrouter",
        label="OpenRouter",
        protocol="openai-compatible",
        base_url="https://openrouter.ai/api/v1",
        api_key_default="{env:OPENROUTER_API_KEY}",
        official_hosts=("openrouter.ai",),
    ),
    "deepseek": ProviderPreset(
        name="deepseek",
        label="DeepSeek",
        protocol="openai-compatible",
        base_url="https://api.deepseek.com",
        api_key_default="{env:DEEPSEEK_API_KEY}",
        official_hosts=("api.deepseek.com",),
    ),
    "groq": ProviderPreset(
        name="groq",
        label="Groq",
        protocol="openai-compatible",
        base_url="https://api.groq.com/openai/v1",
        api_key_default="{env:GROQ_API_KEY}",
        official_hosts=("api.groq.com",),
    ),
    "mistral": ProviderPreset(
        name="mistral",
        label="Mistral",
        protocol="openai-compatible",
        base_url="https://api.mistral.ai/v1",
        api_key_default="{env:MISTRAL_API_KEY}",
        official_hosts=("api.mistral.ai",),
    ),
    "ollama": ProviderPreset(
        name="ollama",
        label="Ollama",
        protocol="openai-compatible",
        base_url="http://localhost:11434/v1",
        api_key_default=None,
        official_hosts=("localhost", "127.0.0.1", "::1", "ollama.com"),
    ),
    "custom": ProviderPreset(
        name="custom",
        label="Custom",
        protocol="openai-compatible",
        base_url=None,
        api_key_default=None,
    ),
}


@dataclass(frozen=True)
class ProviderSpec:
    key: str
    preset: str | None
    protocol: str
    base_url: str
    api_key_ref: str | None = None
    headers: tuple[tuple[str, str], ...] = ()
    gateway_prompt_buffer_tokens: int = 0
    gateway_version: str | None = None
    anthropic_version: str | None = None
    prompt_caching: bool = True
    cache_ttl_seconds: int = 300
    cache_ttl_label: str = "5m"
    cache_ttl_api: str = "client_assumed"
    cache_ttl_value: str | None = None
    cache_free: bool = False
    price_cache_read_per_1m: float | None = None
    price_cache_write_per_1m: float | None = None
    official_hosts: tuple[str, ...] = ()
    legacy_gateway: bool = False

    @property
    def host(self) -> str:
        return (urlparse(self.base_url).hostname or "").lower()

    @property
    def headers_dict(self) -> dict[str, str]:
        return dict(self.headers)


def configured_key_env_names(config: Mapping[str, Any] | None) -> set[str]:
    """Return env var names referenced by provider ``{env:NAME}`` keys."""
    names: set[str] = set()
    if not isinstance(config, Mapping):
        return names
    providers = config.get("providers")
    refs: list[Any] = []
    if isinstance(providers, Mapping) and providers:
        for entry in providers.values():
            if isinstance(entry, Mapping):
                refs.append(entry.get("api_key"))
    else:
        names.add("NINE_ROUTER_API_KEY")
    for ref in refs:
        if isinstance(ref, str) and ref.startswith("{env:") and ref.endswith("}"):
            name = ref[5:-1].strip()
            if name:
                names.add(name)
    return names


def is_official_or_local_host(
    host: str, *, official_hosts: tuple[str, ...] = ()
) -> bool:
    normalized = str(host or "").strip().lower().rstrip(".")
    if not normalized:
        return False
    if normalized in {"localhost", "127.0.0.1", "::1"} or normalized.endswith(".localhost"):
        return True
    for candidate in official_hosts:
        candidate = candidate.lower()
        if normalized == candidate or normalized.endswith("." + candidate):
            return True
    return False


def host_matches_allowlist(host: str, patterns: list[str] | tuple[str, ...]) -> bool:
    """Return whether *host* matches an explicit web network allowlist.

    Patterns are exact hostnames or ``*.example.com`` wildcards (which also
    match the apex ``example.com``).  Matching is case-insensitive and ignores
    a trailing dot.
    """
    normalized = str(host or "").strip().lower().rstrip(".")
    if not normalized:
        return False
    try:
        normalized = str(ipaddress.ip_address(normalized.strip("[]")))
    except ValueError:
        pass
    for raw in patterns:
        pattern = str(raw or "").strip().lower().rstrip(".")
        if not pattern:
            continue
        if pattern.startswith("*."):
            base = pattern[2:]
            if base and (normalized == base or normalized.endswith("." + base)):
                return True
        else:
            try:
                pattern = str(ipaddress.ip_address(pattern.strip("[]")))
            except ValueError:
                pass
            if normalized == pattern:
                return True
    return False


def normalize_allowlist_entries(
    entries: Any, label: str = "allowlist"
) -> list[str]:
    """Validate and normalize a web host allowlist (list of host patterns)."""
    if entries is None:
        return []
    if isinstance(entries, str):
        entries = [entries]
    if not isinstance(entries, (list, tuple)):
        raise ConfigError(f"{label} must be a list of host patterns")
    cleaned: list[str] = []
    for item in entries:
        if not isinstance(item, str) or not item.strip():
            raise ConfigError(f"{label} entries must be non-empty strings")
        pattern = item.strip().lower().rstrip(".")
        if any(ch.isspace() for ch in pattern) or "://" in pattern or "/" in pattern:
            raise ConfigError(
                f"{label} entry {item!r} must be a bare host pattern (no scheme/path)"
            )
        if pattern == "*":
            raise ConfigError(f"{label} must not use wildcard '*'")
        if pattern.startswith("*."):
            base = pattern[2:]
            host_part = base
        elif "*" in pattern:
            raise ConfigError(
                f"{label} entry {item!r} must be exact or '*.domain' wildcard"
            )
        else:
            host_part = pattern
        try:
            parsed_ip = ipaddress.ip_address(host_part.strip("[]"))
            is_ip = True
        except ValueError:
            parsed_ip = None
            is_ip = False
        if is_ip:
            if pattern.startswith("*."):
                raise ConfigError(
                    f"{label} entry {item!r} must not use a wildcard with an IP address"
                )
            pattern = str(parsed_ip)
        else:
            if not re.fullmatch(r"(?=.{1,253}$)[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?(?:\.[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?)*", host_part):
                raise ConfigError(f"{label} entry {item!r} is not a valid hostname")
        if pattern not in cleaned:
            cleaned.append(pattern)
    return cleaned


def web_network_allowlist(config: Mapping[str, Any] | None, tool: str | None = None) -> list[str]:
    """Collect explicit web allowlist patterns from config (empty = public-only)."""
    if not isinstance(config, Mapping):
        return []
    entries: list[str] = []
    tools = config.get("tools")
    if isinstance(tools, Mapping):
        web = tools.get("web")
        if isinstance(web, Mapping):
            for key in ("allowlist", "network_allowlist"):
                value = web.get(key)
                if value is not None:
                    entries.extend(normalize_allowlist_entries(value, f"tools.web.{key}"))
        value = tools.get("network_allowlist")
        if value is not None:
            entries.extend(normalize_allowlist_entries(value, "tools.network_allowlist"))
        if tool:
            tool_name = tool.strip().lower()
            section = tools.get(tool_name)
            if isinstance(section, Mapping):
                for key in ("allowlist", "network_allowlist"):
                    value = section.get(key)
                    if value is not None:
                        entries.extend(
                            normalize_allowlist_entries(
                                value, f"tools.{tool_name}.{key}"
                            )
                        )
    runtime = config.get("runtime")
    if isinstance(runtime, Mapping):
        value = runtime.get("network_allowlist")
        if value is not None:
            entries.extend(
                normalize_allowlist_entries(value, "runtime.network_allowlist")
            )
    result: list[str] = []
    for item in entries:
        if item not in result:
            result.append(item)
    return result


def resolve_provider_preset(name: str) -> ProviderPreset | None:
    return PROVIDER_PRESETS.get(str(name or "").strip().lower())


def _validate_api_key_ref(value: Any, label: str) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str) or not value.strip():
        raise ConfigError(f"{label} must be a non-empty string")
    text = value.strip()
    if text.startswith("{env:"):
        match = _API_KEY_REF_ENV_RE.fullmatch(text)
        if match is None:
            raise ConfigError(
                f"{label} has invalid env reference; expected {{env:NAME}}"
            )
        return text
    if text.startswith("{auth:"):
        match = _API_KEY_REF_AUTH_RE.fullmatch(text)
        if match is None:
            raise ConfigError(
                f"{label} has invalid auth reference; expected {{auth:name}}"
            )
        return text
    if "{" in text or "}" in text:
        raise ConfigError(
            f"{label} must be a literal key, {{env:NAME}}, or {{auth:name}}"
        )
    return text


def resolve_provider(
    config: Mapping[str, Any], provider_name: str | None = None
) -> ProviderSpec:
    """Resolve one provider from config; legacy ``gateway`` maps to 9Router."""
    providers = config.get("providers")
    gateway = config.get("gateway")
    runtime = config.get("runtime", {}) if isinstance(config, Mapping) else {}
    if not isinstance(runtime, Mapping):
        runtime = {}
    requested = str(provider_name or "").strip()
    if not providers:
        if requested not in ("", "9router", "gateway", "custom"):
            raise ConfigError(
                f"provider {requested!r} requires a providers section in config"
            )
        gateway_cfg = gateway if isinstance(gateway, Mapping) else {}
        base_url = str(
            gateway_cfg.get("base_url") or "http://localhost:20128/v1"
        ).strip()
        raw_buffer = runtime.get("gateway_prompt_buffer_tokens", NINE_ROUTER_DEFAULT_BUFFER)
        try:
            buffer_tokens = max(0, int(raw_buffer))
        except (TypeError, ValueError) as exc:
            raise ConfigError(
                "runtime.gateway_prompt_buffer_tokens must be a non-negative integer"
            ) from exc
        raw_ttl = gateway_cfg.get("prompt_cache_ttl")
        if raw_ttl is None:
            raw_ttl = gateway_cfg.get("cache_ttl")
        if raw_ttl is None:
            raw_ttl = gateway_cfg.get("prompt_cache_retention")
        if raw_ttl is None:
            raw_ttl = runtime.get("prompt_cache_ttl")
        if raw_ttl is None:
            raw_ttl = runtime.get("cache_ttl")
        if raw_ttl is None:
            raw_ttl = runtime.get("prompt_cache_retention")
        try:
            default_policy = cache_ttl.resolve_cache_ttl_policy(
                "openai-compatible", preset="9router", configured=raw_ttl
            )
        except ValueError as exc:
            raise ConfigError(f"gateway.prompt_cache_ttl: {exc}") from exc
        return ProviderSpec(
            key="9router",
            preset="9router",
            protocol="openai-compatible",
            base_url=base_url.rstrip("/"),
            api_key_ref="{env:NINE_ROUTER_API_KEY}",
            gateway_prompt_buffer_tokens=buffer_tokens,
            gateway_version=str(gateway_cfg.get("version", "0.6.3") or "0.6.3"),
            cache_ttl_seconds=default_policy.seconds,
            cache_ttl_label=default_policy.label,
            cache_ttl_api=default_policy.api,
            cache_ttl_value=default_policy.wire_value,
            official_hosts=("localhost", "127.0.0.1", "::1"),
            legacy_gateway=True,
        )
    if not isinstance(providers, Mapping) or not providers:
        raise ConfigError("providers must be a non-empty object")
    if requested:
        key = requested
    else:
        key = ""
        models = config.get("models") if isinstance(config, Mapping) else None
        if isinstance(models, Mapping):
            # Prefer the default single-lane role; then planner, then any
            # role whose binding names a configured provider.
            ordered_roles: list[str] = [default_role, "planner", "executor"]
            for extra_role in (
                "worker_free",
                "subagent",
                "fallback",
            ):
                if extra_role not in ordered_roles:
                    ordered_roles.append(extra_role)
            for role_name in ordered_roles:
                binding = models.get(role_name)
                if isinstance(binding, Mapping):
                    candidate = str(binding.get("provider") or "").strip()
                    if candidate and candidate in providers:
                        key = candidate
                        break
        if not key:
            if "9router" in providers:
                key = "9router"
            elif len(providers) == 1:
                key = str(next(iter(providers)))
            else:
                key = str(next(iter(providers)))
    if key not in providers:
        if requested:
            raise ConfigError(f"unknown provider {requested!r}")
        raise ConfigError(
            "provider is required and no configured default provider is available"
        )
    entry = providers.get(key)
    if not isinstance(entry, Mapping):
        raise ConfigError(f"providers.{key} must be an object")
    preset_name_raw = entry.get("preset")
    preset_name = str(preset_name_raw).strip().lower() if preset_name_raw else None
    if preset_name is None and key in PROVIDER_PRESETS and key != "custom":
        preset_name = key
    preset = resolve_provider_preset(preset_name) if preset_name else None
    if preset_name and preset is None:
        raise ConfigError(f"providers.{key}.preset {preset_name!r} is unknown")
    protocol = str(entry.get("type") or (preset.protocol if preset else "")).strip()
    if protocol not in {"openai-compatible", "anthropic"}:
        raise ConfigError(
            f"providers.{key}.type must be 'openai-compatible' or 'anthropic'"
        )
    raw_base_url = entry.get("base_url") or (preset.base_url if preset else None)
    base_url = validate_url(raw_base_url, f"providers.{key}.base_url").rstrip("/")
    if preset_name == "anthropic" and base_url.endswith("/v1"):
        # Normalize common base_url forms; endpoint is always /v1/messages.
        base_url = base_url[: -len("/v1")]
    api_key_ref = _validate_api_key_ref(
        entry.get("api_key") if "api_key" in entry else (preset.api_key_default if preset else None),
        f"providers.{key}.api_key",
    )
    headers: list[tuple[str, str]] = []
    raw_headers = entry.get("headers")
    if raw_headers is not None:
        if not isinstance(raw_headers, Mapping):
            raise ConfigError(f"providers.{key}.headers must be an object")
        for header_name, header_value in raw_headers.items():
            if not isinstance(header_name, str) or not header_name.strip():
                raise ConfigError(f"providers.{key}.headers has an invalid name")
            if not isinstance(header_value, str):
                raise ConfigError(
                    f"providers.{key}.headers.{header_name} must be a string"
                )
            headers.append((header_name.strip(), header_value))
    buffer_value: Any = entry.get("gateway_prompt_buffer_tokens")
    if buffer_value is None:
        buffer_value = entry.get("prompt_buffer_tokens")
    if buffer_value is None:
        buffer_value = preset.prompt_buffer_tokens if preset else 0
    if isinstance(buffer_value, bool) or not isinstance(buffer_value, int) or buffer_value < 0:
        raise ConfigError(
            f"providers.{key}.gateway_prompt_buffer_tokens must be a "
            "non-negative integer"
        )
    gateway_version = entry.get("gateway_version", entry.get("version"))
    if gateway_version is None and preset is not None:
        gateway_version = preset.gateway_version
    anthropic_version = entry.get("anthropic_version")
    if anthropic_version is not None and not isinstance(anthropic_version, str):
        raise ConfigError(f"providers.{key}.anthropic_version must be a string")
    if protocol == "anthropic" and not anthropic_version:
        anthropic_version = ANTHROPIC_DEFAULT_VERSION
    prompt_caching = entry.get("prompt_caching", True)
    if not isinstance(prompt_caching, bool):
        raise ConfigError(f"providers.{key}.prompt_caching must be a boolean")
    raw_ttl = entry.get("prompt_cache_ttl")
    if raw_ttl is None:
        raw_ttl = entry.get("cache_ttl")
    raw_retention = entry.get("prompt_cache_retention")
    if raw_ttl is None and raw_retention is not None:
        raw_ttl = raw_retention
    elif (
        raw_ttl is not None
        and raw_retention is not None
        and str(raw_ttl).strip().lower() != str(raw_retention).strip().lower()
    ):
        raise ConfigError(
            f"providers.{key}.prompt_cache_ttl conflicts with "
            "prompt_cache_retention"
        )
    try:
        ttl_policy = cache_ttl.resolve_cache_ttl_policy(
            protocol,
            preset=preset_name,
            configured=raw_ttl,
        )
    except ValueError as exc:
        raise ConfigError(
            f"providers.{key}.prompt_cache_ttl: {exc}"
        ) from exc
    if not prompt_caching:
        cache_seconds = 0
        cache_label = ""
        cache_api = "disabled"
        cache_wire_value = None
    else:
        cache_seconds = ttl_policy.seconds
        cache_label = ttl_policy.label
        cache_api = ttl_policy.api
        cache_wire_value = ttl_policy.wire_value
    raw_cache_free = entry.get("cache_free", False)
    if not isinstance(raw_cache_free, bool):
        raise ConfigError(f"providers.{key}.cache_free must be a boolean")
    cache_prices: dict[str, float | None] = {}
    for price_key in ("price_cache_read_per_1m", "price_cache_write_per_1m"):
        price_value = entry.get(price_key)
        if price_value is None or price_value == "":
            cache_prices[price_key] = None
            continue
        if (
            isinstance(price_value, bool)
            or not isinstance(price_value, (int, float))
            or not math.isfinite(float(price_value))
            or float(price_value) < 0
        ):
            raise ConfigError(
                f"providers.{key}.{price_key} must be a non-negative number or empty"
            )
        cache_prices[price_key] = float(price_value)
    return ProviderSpec(
        key=str(key),
        preset=preset_name,
        protocol=protocol,
        base_url=base_url,
        api_key_ref=api_key_ref,
        headers=tuple(headers),
        gateway_prompt_buffer_tokens=int(buffer_value),
        gateway_version=str(gateway_version) if gateway_version is not None else None,
        anthropic_version=anthropic_version if protocol == "anthropic" else None,
        prompt_caching=prompt_caching,
        cache_ttl_seconds=cache_seconds,
        cache_ttl_label=cache_label,
        cache_ttl_api=cache_api,
        cache_ttl_value=cache_wire_value,
        cache_free=bool(raw_cache_free),
        price_cache_read_per_1m=cache_prices["price_cache_read_per_1m"],
        price_cache_write_per_1m=cache_prices["price_cache_write_per_1m"],
        official_hosts=preset.official_hosts if preset else (),
    )


def validate_providers_config(
    data: Mapping[str, Any], *, source: str = "config"
) -> None:
    providers = data.get("providers")
    if not isinstance(providers, Mapping):
        return
    for key in providers:
        try:
            resolve_provider(data, str(key))
        except ConfigError as exc:
            raise ConfigError(f"{source}: {exc}") from exc


def provider_base_url(config: Mapping[str, Any], provider_name: str | None = None) -> str:
    return resolve_provider(config, provider_name).base_url


def binding_provider_name(config: Mapping[str, Any], binding: Mapping[str, Any]) -> str:
    providers = config.get("providers")
    if isinstance(providers, Mapping) and providers:
        name = binding.get("provider")
        if not isinstance(name, str) or not name.strip():
            raise ConfigError("model binding provider is required")
        return name.strip()
    return "9router"


def resolve_all_bindings(config: Mapping[str, Any]) -> list[dict[str, str]]:
    """Return unique configured bindings for the ``/model`` picker."""
    models = config.get("models", {}) if isinstance(config, Mapping) else {}
    if not isinstance(models, Mapping):
        return []
    providers = config.get("providers")
    has_providers = isinstance(providers, Mapping) and bool(providers)
    results: list[dict[str, str]] = []
    seen: set[tuple[str, str]] = set()

    def add(provider: str, model_id: str, role: str) -> None:
        key = (provider, model_id)
        if key in seen or not model_id:
            return
        seen.add(key)
        results.append({"provider": provider, "id": model_id, "role": role})

    for role in ("executor", "planner"):
        binding = models.get(role)
        if not isinstance(binding, Mapping):
            continue
        model_id = str(binding.get("id") or "").strip()
        provider = str(binding.get("provider") or ("9router" if not has_providers else "")).strip()
        if provider and model_id:
            add(provider, model_id, role)
        fallback = binding.get("fallback")
        if isinstance(fallback, str) and fallback.strip():
            fb_provider = provider
            fb_id = fallback.strip()
            if has_providers and ":" in fb_id:
                maybe_provider, maybe_id = fb_id.split(":", 1)
                if maybe_provider in (providers or {}):
                    fb_provider, fb_id = maybe_provider, maybe_id
            elif has_providers and "/" in fb_id:
                maybe_provider, maybe_id = fb_id.split("/", 1)
                if maybe_provider in (providers or {}):
                    fb_provider, fb_id = maybe_provider, maybe_id
            add(fb_provider, fb_id, "fallback")
        elif isinstance(fallback, Mapping):
            fb_provider = str(fallback.get("provider") or provider)
            fb_id = str(fallback.get("id") or "").strip()
            if fb_provider and fb_id:
                add(fb_provider, fb_id, "fallback")
    worker = models.get("worker_free")
    if isinstance(worker, list):
        for item in worker:
            if isinstance(item, str) and item.strip():
                add("9router" if not has_providers else "9router", item.strip(), "worker_free")
            elif isinstance(item, Mapping):
                model_id = str(item.get("id") or "").strip()
                provider = str(item.get("provider") or ("9router" if not has_providers else "")).strip()
                if provider and model_id:
                    add(provider, model_id, "worker_free")
    return results
