"""Shared v0.5 onboarding flows: provider/model selection, config writes/migration.

All interactive front-ends (CLI ``connect``, REPL ``/connect`` and TUI) use
these helpers so config edits preserve JSONC comments, create/update the global
config when the packaged default is active, and migrate legacy ``gateway``
configs with a ``.bak`` backup.
"""

from __future__ import annotations

import builtins
import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import httpx

from delta_harness.config import (
    ConfigError,
    PACKAGE_DEFAULT_CONFIG,
    delete_jsonc_path,
    global_config_target,
    parse_jsonc,
    set_jsonc_path,
    validate_url,
    write_validated_config_text,
)
from delta_harness.providers import (
    ANTHROPIC_DEFAULT_VERSION,
    PROVIDER_PRESETS,
    resolve_provider,
)

__all__ = [
    "ConnectPlan",
    "ConnectResult",
    "OnboardingError",
    "ProviderChoice",
    "apply_connect_config",
    "clear_provider_model_metadata",
    "choose_model_via_prompt",
    "existing_key_usable",
    "fetch_provider_models",
    "is_legacy_gateway_config",
    "list_provider_choices",
    "migrate_legacy_gateway_text",
    "normalize_custom_provider",
    "parse_model_command_args",
    "parse_model_selection",
    "persist_model_bindings",
    "persist_reasoning_effort",
    "prompt_connect_base_url",
    "prompt_connect_plan",
    "prompt_custom_provider",
    "provider_model_metadata",
    "provider_protocol_for",
    "resolve_auth_name",
    "resolve_base_url_for_provider",
    "resolve_connect_base_url_prefill",
    "resolve_model_choice",
    "resolve_official_base_url",
    "select_provider_name",
    "url_host_display",
    "url_warning",
    "validate_connect_base_url",
]

_AUTH_REF_RE = re.compile(r"^\{auth:([A-Za-z0-9_.-]+)\}$")
_CUSTOM_NAME_RE = re.compile(r"^[A-Za-z0-9_.-]+$")
_LOCAL_HOSTS = {"localhost", "127.0.0.1", "::1"}


class OnboardingError(RuntimeError):
    """Raised for invalid onboarding/migration input or cancelled migration."""


@dataclass(frozen=True)
class ProviderChoice:
    name: str
    kind: str  # existing | preset | custom
    protocol: str | None = None
    base_url: str | None = None
    preset: str | None = None


@dataclass(frozen=True)
class ConnectPlan:
    provider: str
    protocol: str
    base_url: str
    auth_name: str
    api_key: str | None
    existing_model: str = ""


@dataclass(frozen=True)
class ConnectResult:
    config_path: Path
    data: dict[str, Any]
    migrated: bool
    backup_path: Path | None
    provider: str
    auth_name: str
    base_url: str
    model_id: str | None
    protocol: str = "openai-compatible"


def _input_reader(input_fn: Callable[[str], str] | None) -> Callable[[str], str]:
    return input_fn or builtins.input


def _read_input(
    prompt: str, input_fn: Callable[[str], str] | None
) -> str | None:
    try:
        return str(_input_reader(input_fn)(prompt) or "")
    except (EOFError, OSError, KeyboardInterrupt):
        return None


def _safe_input(prompt: str, input_fn: Callable[[str], str] | None) -> str:
    value = _read_input(prompt, input_fn)
    return "" if value is None else value


def is_local_host(host: str) -> bool:
    normalized = str(host or "").strip().lower().rstrip(".")
    return normalized in _LOCAL_HOSTS or normalized.endswith(".localhost")


def validate_connect_base_url(value: Any, label: str = "base_url") -> str:
    """Validate a connect URL and reject non-local plain HTTP."""
    text = validate_url(value, label)
    parsed = urlparse(text)
    host = (parsed.hostname or "").strip().lower().rstrip(".")
    if parsed.scheme.lower() == "http" and not is_local_host(host):
        raise OnboardingError(
            f"{label} http:// non-lokal ditolak ({host or text!r}); "
            "gunakan https:// atau host lokal (localhost/127.0.0.1)."
        )
    return text


def url_host_display(value: Any) -> str:
    """Return the real host[:port] from a URL for display in the top bar."""
    text = str(value or "").strip()
    if not text:
        return ""
    parsed = urlparse(text)
    host = (parsed.hostname or "").strip().lower()
    if not host:
        return ""
    try:
        port = parsed.port
    except ValueError:
        port = None
    scheme = (parsed.scheme or "").lower()
    default_port = (scheme == "http" and port == 80) or (
        scheme == "https" and port == 443
    )
    if port is not None and not default_port:
        if ":" in host:
            host = f"[{host}]"
        return f"{host}:{port}"
    return host


def _normalized_url(value: str) -> str:
    from delta_harness.auth import normalize_base_url

    try:
        return normalize_base_url(str(value or ""))
    except Exception:
        return str(value or "").strip().lower().rstrip("/")


def list_provider_choices(
    config: Mapping[str, Any] | None,
) -> list[ProviderChoice]:
    """List existing providers, all presets, and custom (no implicit default)."""
    choices: list[ProviderChoice] = []
    seen: set[str] = set()
    providers = (
        config.get("providers") if isinstance(config, Mapping) else None
    )
    if isinstance(providers, Mapping):
        for raw_name, entry in providers.items():
            if not isinstance(entry, Mapping):
                continue
            name = str(raw_name)
            if name.lower() in seen:
                continue
            raw_preset = str(entry.get("preset") or "").strip().lower()
            preset = (
                PROVIDER_PRESETS.get(raw_preset)
                if raw_preset
                else PROVIDER_PRESETS.get(name.lower())
            )
            protocol = str(
                entry.get("type")
                or (preset.protocol if preset is not None else "openai-compatible")
            )
            base_url = entry.get("base_url") or (
                preset.base_url if preset is not None else None
            )
            choices.append(
                ProviderChoice(
                    name=name,
                    kind="existing",
                    protocol=protocol,
                    base_url=str(base_url) if base_url else None,
                    preset=(
                        preset.name
                        if preset is not None and preset.name != "custom"
                        else None
                    ),
                )
            )
            seen.add(name.lower())
    for preset_name, preset in PROVIDER_PRESETS.items():
        if preset.name == "custom":
            continue
        if preset_name.lower() in seen:
            continue
        choices.append(
            ProviderChoice(
                name=preset.name,
                kind="preset",
                protocol=preset.protocol,
                base_url=preset.base_url,
                preset=preset.name,
            )
        )
        seen.add(preset_name.lower())
    if "custom" not in seen:
        choices.append(
            ProviderChoice(
                name="custom",
                kind="custom",
                protocol=None,
                base_url=None,
                preset=None,
            )
        )
    return choices


def provider_protocol_for(
    config: Mapping[str, Any] | None, provider: str
) -> str:
    clean = str(provider or "").strip()
    preset = PROVIDER_PRESETS.get(clean.lower())
    if preset is not None and preset.name != "custom":
        return preset.protocol
    providers = config.get("providers") if isinstance(config, Mapping) else None
    if isinstance(providers, Mapping):
        entry = providers.get(clean)
        if isinstance(entry, Mapping):
            raw_type = str(entry.get("type") or "").strip()
            if raw_type in {"openai-compatible", "anthropic"}:
                return raw_type
            entry_preset = str(entry.get("preset") or "").strip().lower()
            if entry_preset in PROVIDER_PRESETS and entry_preset != "custom":
                return PROVIDER_PRESETS[entry_preset].protocol
    return "openai-compatible"


def normalize_custom_provider(
    name: str | None, protocol: str | None
) -> tuple[str, str]:
    clean_name = str(name or "").strip()
    if not clean_name:
        raise OnboardingError("Nama provider custom wajib diisi.")
    if not _CUSTOM_NAME_RE.fullmatch(clean_name):
        raise OnboardingError(
            "Nama provider custom hanya boleh huruf, angka, '.', '_' atau '-'."
        )
    raw = str(protocol or "").strip().lower()
    if raw in {"", "1", "openai", "openai-compatible", "openai_compatible"}:
        resolved = "openai-compatible"
    elif raw in {"2", "anthropic"}:
        resolved = "anthropic"
    else:
        raise OnboardingError(
            "Tipe provider harus 'openai-compatible' atau 'anthropic'."
        )
    return clean_name, resolved


def prompt_custom_provider(
    *,
    input_fn: Callable[[str], str] | None = None,
    output_fn: Callable[[str], None] | None = None,
) -> tuple[str, str]:
    out = output_fn or print
    out("Provider custom:")
    name = _read_input("Nama provider (mis. proxy): ", input_fn)
    if name is None or not name.strip():
        raise OnboardingError(
            "Provider custom dibatalkan: nama provider wajib diisi."
        )
    out("Tipe provider:")
    out("  1. openai-compatible")
    out("  2. anthropic")
    type_raw = _read_input(
        "Tipe provider [1|2] (default 1)> ", input_fn
    )
    if type_raw is None:
        raise OnboardingError("Provider custom dibatalkan: input ditutup.")
    return normalize_custom_provider(name, type_raw)


def resolve_official_base_url(
    config: Mapping[str, Any] | None,
    provider: str,
    *,
    custom: bool = False,
) -> str | None:
    clean = str(provider or "").strip()
    if custom or clean.lower() == "custom":
        return None
    providers = config.get("providers") if isinstance(config, Mapping) else None
    if isinstance(providers, Mapping) and clean in providers:
        entry = providers.get(clean)
        if isinstance(entry, Mapping):
            raw_preset = str(entry.get("preset") or "").strip().lower()
            if raw_preset == "custom":
                return None
            preset = (
                PROVIDER_PRESETS.get(raw_preset)
                if raw_preset
                else PROVIDER_PRESETS.get(clean.lower())
            )
            if preset is not None and preset.name != "custom" and preset.base_url:
                return preset.base_url
            return None
    preset = PROVIDER_PRESETS.get(clean.lower())
    if preset is not None and preset.name != "custom" and preset.base_url:
        return preset.base_url
    return None


def resolve_connect_base_url_prefill(
    config: Mapping[str, Any] | None,
    provider: str,
    *,
    custom: bool = False,
) -> str:
    try:
        return resolve_base_url_for_provider(config, provider)
    except OnboardingError:
        if custom or str(provider or "").strip().lower() == "custom":
            return ""
        raise


def url_warning(
    provider: str, base_url: str, official_url: str | None
) -> str | None:
    text = str(base_url or "").strip()
    if not text:
        return None
    host = url_host_display(text)
    if official_url:
        if _normalized_url(text) == _normalized_url(official_url):
            return None
        return (
            f"PERINGATAN: base_url {text} untuk provider {provider} berbeda "
            f"dari URL resmi ({official_url}). API key dan data akan dikirim "
            f"ke host {host}."
        )
    return (
        f"PERINGATAN: base_url {text} untuk provider {provider} bukan URL "
        f"preset resmi (custom). API key dan data akan dikirim ke host {host}."
    )


def prompt_connect_base_url(
    provider: str,
    base_url: str,
    *,
    official_url: str | None = None,
    input_fn: Callable[[str], str] | None = None,
    output_fn: Callable[[str], None] | None = None,
) -> str:
    out = output_fn or print
    label = str(provider or "provider").strip() or "provider"
    prefill = str(base_url or "").strip()
    if prefill:
        prompt = (
            f"Base URL untuk {label} [{prefill}] "
            "(Enter=pertahankan, bisa diedit): "
        )
    else:
        prompt = f"Base URL untuk {label}: "
    raw = _read_input(prompt, input_fn)
    if raw is None:
        raise OnboardingError(
            f"Connect dibatalkan: base_url untuk {label} tidak dikonfirmasi."
        )
    chosen = raw.strip() or prefill
    if not chosen:
        raise OnboardingError("base_url wajib diisi.")
    validated = validate_connect_base_url(chosen, "base_url")
    warning = url_warning(label, validated, official_url)
    if warning:
        out(warning)
        # A mismatched official preset URL, or accepting a non-official URL
        # prefilled from project config, requires explicit confirmation.
        # A URL freshly typed for a custom provider is already an explicit
        # choice at this step.
        accepting_config_prefill = bool(prefill) and not raw.strip()
        if official_url is not None or accepting_config_prefill:
            answer = _read_input("Lanjutkan dengan URL ini? [y/N]: ", input_fn)
            if answer is None or answer.strip().lower() not in {"y", "ya", "yes"}:
                raise OnboardingError(
                    "URL tidak dikonfirmasi; connect dibatalkan."
                )
    return validated


def existing_key_usable(
    config: Mapping[str, Any] | None,
    provider: str,
    auth_name: str,
    base_url: str,
) -> bool:
    """True only when an auth key exists and is bound to the same URL."""
    clean_auth = str(auth_name or "").strip()
    if not clean_auth:
        return False
    providers = config.get("providers") if isinstance(config, Mapping) else None
    entry = (
        providers.get(provider)
        if isinstance(providers, Mapping) and provider in providers
        else None
    )
    if not isinstance(entry, Mapping):
        return False
    ref = entry.get("api_key")
    if not isinstance(ref, str) or ref.strip() != f"{{auth:{clean_auth}}}":
        return False
    try:
        from delta_harness.auth import resolve_auth_entry

        resolve_auth_entry(clean_auth, base_url)
    except Exception:
        return False
    return True


def prompt_connect_plan(
    config: Mapping[str, Any] | None,
    provider_name: str | None = None,
    *,
    auth_name: str | None = None,
    base_url: str | None = None,
    input_fn: Callable[[str], str] | None = None,
    output_fn: Callable[[str], None] | None = None,
    getpass_fn: Callable[[str], str] | None = None,
) -> ConnectPlan:
    """Run provider -> URL -> custom -> API key prompts without network I/O."""
    out = output_fn or print
    try:
        selected = select_provider_name(
            config,
            provider_name,
            input_fn=input_fn,
            output_fn=out,
        )
    except OnboardingError:
        raise
    is_custom = selected.strip().lower() == "custom"
    protocol = ""
    provider = selected
    if is_custom:
        provider, protocol = prompt_custom_provider(
            input_fn=input_fn, output_fn=out
        )
    else:
        provider = selected
        protocol = provider_protocol_for(config, provider)
    prefill = resolve_connect_base_url_prefill(
        config, provider, custom=is_custom
    )
    official = resolve_official_base_url(
        config, provider, custom=is_custom
    )
    if base_url is not None and str(base_url).strip():
        confirmed_url = validate_connect_base_url(
            str(base_url).strip(), "base_url"
        )
        warning = url_warning(provider, confirmed_url, official)
        if warning:
            out(warning)
    else:
        confirmed_url = prompt_connect_base_url(
            provider,
            prefill,
            official_url=official,
            input_fn=input_fn,
            output_fn=out,
        )
    if is_custom:
        # Custom type was already chosen; keep it even if base_url prefill
        # came from an existing entry with another type.
        pass
    resolved_auth = resolve_auth_name(config, provider, auth_name)
    usable = existing_key_usable(
        config, provider, resolved_auth, confirmed_url
    )
    key_prompt = (
        f"API key untuk {provider} (tersamar; kosong=pertahankan key lama)> "
        if usable
        else f"API key untuk {provider} (tersamar)> "
    )
    getpass_reader = getpass_fn
    if getpass_reader is None:
        import getpass as getpass_mod

        getpass_reader = getpass_mod.getpass
    try:
        raw_key = getpass_reader(key_prompt)
    except (EOFError, OSError, KeyboardInterrupt):
        raise OnboardingError(
            f"Connect dibatalkan untuk provider {provider}. "
            f"Jalankan /connect {provider} atau delta-harness connect {provider}."
        ) from None
    secret = str(raw_key or "").strip()
    api_key: str | None
    if not secret:
        if usable:
            api_key = None
        else:
            raise OnboardingError(
                f"Connect dibatalkan: API key untuk provider {provider} kosong. "
                f"Jalankan /connect {provider} atau delta-harness connect {provider}."
            )
    else:
        api_key = secret
    existing_model = ""
    models_cfg = config.get("models") if isinstance(config, Mapping) else None
    if isinstance(models_cfg, Mapping):
        for role_name in ("executor", "planner"):
            role_cfg = models_cfg.get(role_name)
            if (
                isinstance(role_cfg, Mapping)
                and role_cfg.get("id")
                and str(role_cfg.get("provider") or "") == provider
            ):
                existing_model = str(role_cfg["id"])
                break
    return ConnectPlan(
        provider=provider,
        protocol=protocol,
        base_url=confirmed_url,
        auth_name=resolved_auth,
        api_key=api_key,
        existing_model=existing_model,
    )


def is_legacy_gateway_config(data: Mapping[str, Any]) -> bool:
    gateway = data.get("gateway")
    providers = data.get("providers")
    return isinstance(gateway, Mapping) and not (
        isinstance(providers, Mapping) and bool(providers)
    )


def migrate_legacy_gateway_text(
    text: str, *, source: str = "<config>"
) -> str:
    """Migrate a legacy ``gateway`` config into ``providers.9router``."""
    data = parse_jsonc(text, source=source)
    gateway = data.get("gateway")
    gateway_cfg = gateway if isinstance(gateway, Mapping) else {}
    runtime = data.get("runtime")
    runtime_cfg = runtime if isinstance(runtime, Mapping) else {}
    base_url = str(
        gateway_cfg.get("base_url") or PROVIDER_PRESETS["9router"].base_url
    ).strip()
    entry: dict[str, Any] = {
        "preset": "9router",
        "type": "openai-compatible",
        "base_url": base_url,
        "api_key": "{env:NINE_ROUTER_API_KEY}",
    }
    gateway_version = gateway_cfg.get("version")
    if isinstance(gateway_version, str) and gateway_version.strip():
        entry["gateway_version"] = gateway_version.strip()
    if "gateway_prompt_buffer_tokens" in runtime_cfg:
        entry["gateway_prompt_buffer_tokens"] = runtime_cfg[
            "gateway_prompt_buffer_tokens"
        ]
    updated = set_jsonc_path(
        text, ["providers", "9router"], entry, source=source
    )
    updated = delete_jsonc_path(updated, ["gateway"], source=source)
    models = data.get("models")
    if isinstance(models, Mapping):
        for role in ("planner", "executor"):
            binding = models.get(role)
            if isinstance(binding, Mapping):
                updated = set_jsonc_path(
                    updated, ["models", role, "provider"], "9router", source=source
                )
    parse_jsonc(updated, source=source)
    return updated


def resolve_auth_name(
    config: Mapping[str, Any] | None,
    provider: str,
    explicit: str | None = None,
) -> str:
    clean_explicit = str(explicit or "").strip()
    if clean_explicit:
        return clean_explicit
    providers = config.get("providers") if isinstance(config, Mapping) else None
    if isinstance(providers, Mapping):
        entry = providers.get(provider)
        if isinstance(entry, Mapping):
            ref = entry.get("api_key")
            if isinstance(ref, str):
                match = _AUTH_REF_RE.fullmatch(ref.strip())
                if match is not None:
                    return match.group(1)
    return provider


def resolve_base_url_for_provider(
    config: Mapping[str, Any] | None,
    provider: str,
    *,
    base_url: str | None = None,
) -> str:
    clean_provider = str(provider or "").strip()
    if base_url is not None and str(base_url).strip():
        return validate_url(str(base_url), "base_url")
    if not clean_provider:
        raise OnboardingError("provider wajib diisi")
    providers = config.get("providers") if isinstance(config, Mapping) else None
    if isinstance(providers, Mapping) and clean_provider in providers:
        try:
            return resolve_provider(config, clean_provider).base_url
        except ConfigError as exc:
            raise OnboardingError(str(exc)) from exc
    if clean_provider in ("9router", "gateway") and isinstance(config, Mapping):
        gateway = config.get("gateway")
        if isinstance(gateway, Mapping) and gateway.get("base_url"):
            return validate_url(
                str(gateway["base_url"]), "gateway.base_url"
            )
    preset = PROVIDER_PRESETS.get(clean_provider.lower())
    if preset is not None and preset.base_url:
        return validate_url(preset.base_url, f"{clean_provider}.base_url")
    if clean_provider == "custom":
        raise OnboardingError(
            "provider custom membutuhkan --base-url atau base_url di config"
        )
    raise OnboardingError(f"provider {clean_provider!r} tidak dikenal")


def select_provider_name(
    config: Mapping[str, Any] | None,
    raw: str | None,
    *,
    input_fn: Callable[[str], str] | None = None,
    output_fn: Callable[[str], None] | None = None,
    default_provider: str | None = None,
) -> str:
    """Return an explicitly chosen provider; never auto-pick the active one."""
    clean = str(raw or "").strip()
    if clean:
        return clean
    out = output_fn or print
    choices = list_provider_choices(config)
    out("Provider tersedia:")
    for index, choice in enumerate(choices, start=1):
        detail = choice.kind
        if choice.base_url:
            detail = f"{detail}, {choice.base_url}"
        out(f"  {index}. {choice.name} ({detail})")
    answer = _read_input(
        "Pilih provider [nomor|nama] (wajib dipilih)> ", input_fn
    )
    text = "" if answer is None else answer.strip()
    if not text:
        raise OnboardingError(
            "Provider belum dipilih; jalankan /connect lalu pilih provider "
            "dari daftar (atau /connect <provider>)."
        )
    if text.isdigit():
        index = int(text)
        if 1 <= index <= len(choices):
            return choices[index - 1].name
        raise OnboardingError(f"Nomor provider {index} tidak tersedia.")
    for choice in choices:
        if choice.name.lower() == text.lower():
            return choice.name
    raise OnboardingError(
        f"Provider {text!r} tidak dikenal; pilih nomor dari daftar atau 'custom'."
    )


def fetch_provider_models(
    provider: str,
    base_url: str,
    api_key: str | None,
    *,
    protocol: str | None = None,
    timeout: float = 1.5,
    transport: httpx.BaseTransport | None = None,
) -> list[str]:
    """Best-effort GET model list from an OpenAI-compatible/Anthropic provider."""
    clean_provider = str(provider or "").strip().lower()
    resolved_protocol = str(protocol or "").strip()
    if not resolved_protocol:
        preset = PROVIDER_PRESETS.get(clean_provider)
        resolved_protocol = preset.protocol if preset is not None else "openai-compatible"
    base = str(base_url or "").strip().rstrip("/")
    if not base:
        return []
    headers = {"Accept": "application/json"}
    if resolved_protocol == "anthropic":
        url = f"{base}/models" if base.endswith("/v1") else f"{base}/v1/models"
        headers["anthropic-version"] = ANTHROPIC_DEFAULT_VERSION
        if api_key:
            headers["x-api-key"] = str(api_key)
    else:
        url = f"{base}/models"
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"
    try:
        with httpx.Client(
            timeout=timeout, transport=transport, follow_redirects=False
        ) as client:
            response = client.get(url, headers=headers)
        if response.status_code >= 400:
            return []
        payload = response.json()
    except Exception:
        return []
    if not isinstance(payload, Mapping):
        return []
    raw_items = payload.get("data")
    if not isinstance(raw_items, list):
        return []
    models: list[str] = []
    seen: set[str] = set()
    metadata: dict[str, dict[str, Any]] = {}
    for item in raw_items:
        model_id = None
        item_meta: dict[str, Any] = {}
        if isinstance(item, Mapping):
            value = item.get("id") or item.get("name")
            if isinstance(value, str):
                model_id = value.strip()
            for key in (
                "supported_effort",
                "supported_efforts",
                "reasoning_effort",
                "reasoning_levels",
                "effort_levels",
                "capabilities",
                "reasoning",
                "metadata",
            ):
                if key in item:
                    item_meta[key] = item.get(key)
        elif isinstance(item, str):
            model_id = item.strip()
        if model_id and model_id not in seen:
            seen.add(model_id)
            models.append(model_id)
            if item_meta:
                metadata[model_id] = item_meta
    if metadata:
        _MODEL_METADATA_CACHE[(clean_provider, base.lower())] = dict(metadata)
    return models


# Cached reasoning metadata parsed from provider ``/models`` responses.  Keyed
# by ``(provider, normalized base_url)``; never contains credentials.
_MODEL_METADATA_CACHE: dict[tuple[str, str], dict[str, dict[str, Any]]] = {}


def provider_model_metadata(
    provider: str, base_url: str = ""
) -> dict[str, dict[str, Any]]:
    """Return cached per-model metadata for a provider/base_url pair."""
    clean_provider = str(provider or "").strip().lower()
    base = str(base_url or "").strip().rstrip("/").lower()
    if (clean_provider, base) in _MODEL_METADATA_CACHE:
        return dict(_MODEL_METADATA_CACHE[(clean_provider, base)])
    if base:
        for (prov, cached_base), value in _MODEL_METADATA_CACHE.items():
            if prov == clean_provider and cached_base == base:
                return dict(value)
    # Fall back to any cached entry for this provider.
    merged: dict[str, dict[str, Any]] = {}
    for (prov, _base), value in _MODEL_METADATA_CACHE.items():
        if prov == clean_provider:
            merged.update(value)
    return merged


def clear_provider_model_metadata() -> None:
    """Clear the cached provider model metadata (tests)."""
    _MODEL_METADATA_CACHE.clear()


def resolve_model_choice(
    raw: str | None,
    models: Sequence[str],
    *,
    default_model: str | None = None,
) -> str | None:
    text = str(raw or "").strip()
    if not text:
        if default_model:
            return default_model
        if models:
            return str(models[0])
        return None
    if text.isdigit():
        index = int(text)
        if 1 <= index <= len(models):
            return str(models[index - 1])
        raise OnboardingError(
            f"Nomor model {index} tidak tersedia (1..{len(models)})."
        )
    return text


def choose_model_via_prompt(
    provider_label: str,
    models: Sequence[str],
    *,
    input_fn: Callable[[str], str] | None = None,
    output_fn: Callable[[str], None] | None = None,
    existing_model: str | None = None,
) -> str | None:
    out = output_fn or print
    model_list = [str(item) for item in models]
    if model_list:
        out(f"Model tersedia untuk {provider_label}:")
        for index, model_id in enumerate(model_list, start=1):
            out(f"  {index}. {model_id}")
        prompt = (
            f"Pilih model untuk {provider_label} [1-{len(model_list)}|id manual] "
            "(kosong=default)> "
        )
    else:
        out(
            f"Daftar model {provider_label} tidak tersedia; ketik id model manual."
        )
        prompt = (
            f"ID model untuk {provider_label} (kosong=lewati"
            + (f", sekarang {existing_model}" if existing_model else "")
            + ")> "
        )
    raw = _safe_input(prompt, input_fn)
    try:
        return resolve_model_choice(raw, model_list)
    except OnboardingError as exc:
        out(str(exc))
        return None


def _target_for_config(
    config_path: Path,
    source: str | None,
) -> tuple[Path, str]:
    cfg_path = Path(config_path).expanduser()
    resolved = cfg_path.resolve() if cfg_path.exists() else cfg_path
    is_package = source == "package" or resolved == PACKAGE_DEFAULT_CONFIG.resolve()
    if is_package:
        target = global_config_target()
        if target.is_file():
            return target, target.read_text(encoding="utf-8-sig")
        return target, PACKAGE_DEFAULT_CONFIG.read_text(encoding="utf-8-sig")
    if not cfg_path.is_file():
        raise OnboardingError(f"config file not found: {cfg_path}")
    return resolved, cfg_path.read_text(encoding="utf-8-sig")


def apply_connect_config(
    *,
    config_path: Path,
    workspace: Path,
    source: str = "explicit",
    provider: str,
    auth_name: str,
    base_url: str,
    model_id: str | None = None,
    protocol: str | None = None,
    confirm_migration: Callable[[str], bool] | None = None,
    migration_decision: bool | None = None,
    backup: bool = True,
) -> ConnectResult:
    """Edit/validate/write active or global config for a successful connect."""
    clean_provider = str(provider or "").strip()
    clean_auth = str(auth_name or "").strip()
    if not clean_provider:
        raise OnboardingError("provider wajib diisi")
    if not clean_auth:
        raise OnboardingError("nama auth wajib diisi")
    resolved_base = validate_connect_base_url(
        str(base_url or "").strip(), "base_url"
    )
    clean_model = str(model_id or "").strip() or None
    target, base_text = _target_for_config(Path(config_path), source)
    initial_data = parse_jsonc(base_text, source=str(target))
    migrated = False
    if is_legacy_gateway_config(initial_data):
        decision = migration_decision
        if decision is None:
            if confirm_migration is None:
                decision = False
            else:
                decision = bool(
                    confirm_migration(
                        "Config legacy 'gateway' ditemukan. Migrasikan ke "
                        "providers.9router dengan backup <config>.bak? [y/N]: "
                    )
                )
        if not decision:
            raise OnboardingError(
                "Migrasi config legacy dibatalkan; config tidak diubah."
            )
        text = migrate_legacy_gateway_text(base_text, source=str(target))
        migrated = True
    else:
        text = base_text
    data_after_migration = parse_jsonc(text, source=str(target))
    providers_after = data_after_migration.get("providers")
    existing_entry = (
        providers_after.get(clean_provider)
        if isinstance(providers_after, Mapping)
        and isinstance(providers_after.get(clean_provider), Mapping)
        else {}
    )
    preset = PROVIDER_PRESETS.get(clean_provider.lower())
    if preset is None:
        existing_preset = str(existing_entry.get("preset") or "").strip().lower()
        if existing_preset:
            preset = PROVIDER_PRESETS.get(existing_preset)
    is_custom_entry = preset is None or preset.name == "custom"
    chosen_protocol = str(protocol or "").strip()
    if chosen_protocol and chosen_protocol not in {
        "openai-compatible",
        "anthropic",
    }:
        raise OnboardingError(
            "Tipe provider harus 'openai-compatible' atau 'anthropic'."
        )
    if is_custom_entry:
        if not chosen_protocol:
            chosen_protocol = str(
                existing_entry.get("type") or "openai-compatible"
            )
        if preset is not None and preset.name == "custom":
            # Custom providers are stored under their chosen name without a
            # generic preset marker.
            text = delete_jsonc_path(
                text,
                ["providers", clean_provider, "preset"],
                source=str(target),
            )
    else:
        if not chosen_protocol:
            chosen_protocol = preset.protocol
        text = set_jsonc_path(
            text,
            ["providers", clean_provider, "preset"],
            preset.name,
            source=str(target),
        )
    text = set_jsonc_path(
        text,
        ["providers", clean_provider, "type"],
        chosen_protocol,
        source=str(target),
    )
    text = set_jsonc_path(
        text,
        ["providers", clean_provider, "base_url"],
        resolved_base,
        source=str(target),
    )
    text = set_jsonc_path(
        text,
        ["providers", clean_provider, "api_key"],
        f"{{auth:{clean_auth}}}",
        source=str(target),
    )
    models = data_after_migration.get("models")
    for role in ("planner", "executor"):
        binding = models.get(role) if isinstance(models, Mapping) else None
        existing_id = (
            str(binding.get("id") or "").strip()
            if isinstance(binding, Mapping)
            else ""
        )
        if not clean_model and not existing_id:
            # Leave role unconfigured until a model is chosen.
            continue
        text = set_jsonc_path(
            text, ["models", role, "provider"], clean_provider, source=str(target)
        )
        if clean_model:
            text = set_jsonc_path(
                text, ["models", role, "id"], clean_model, source=str(target)
            )
        text = delete_jsonc_path(text, ["models", role, "fallback"], source=str(target))
    original_target_existed = target.is_file()
    final_data = parse_jsonc(text, source=str(target))
    # Validate before writing/backup so a bad edit never overwrites a config.
    from delta_harness.config import _validate_config

    _validate_config(final_data, path=target)
    write_validated_config_text(
        target, text, backup_original=bool(migrated and backup and original_target_existed)
    )
    backup_path: Path | None = None
    if migrated and backup and original_target_existed:
        candidate = target.with_name(target.name + ".bak")
        if candidate.is_file():
            backup_path = candidate.resolve()
    return ConnectResult(
        config_path=target.resolve(),
        data=final_data,
        migrated=migrated,
        backup_path=backup_path,
        provider=clean_provider,
        auth_name=clean_auth,
        base_url=resolved_base,
        model_id=clean_model,
        protocol=chosen_protocol,
    )


def persist_model_bindings(
    *,
    config_path: Path | None,
    config_data: Mapping[str, Any],
    roles: Sequence[str],
    provider: str | None,
    model_id: str,
    source: str | None = None,
) -> tuple[Path | None, dict[str, Any] | None]:
    """Persist role model bindings, skipping legacy gateway-only configs."""
    if config_path is None:
        return None, None
    providers = config_data.get("providers")
    has_providers = isinstance(providers, Mapping) and bool(providers)
    if is_legacy_gateway_config(config_data) or not has_providers:
        # Never mutate tracked legacy gateway configs from slash/model commands.
        return None, None
    target, text = _target_for_config(Path(config_path), source)
    for role in roles:
        text = set_jsonc_path(
            text, ["models", role, "id"], model_id, source=str(target)
        )
        if provider:
            text = set_jsonc_path(
                text, ["models", role, "provider"], provider, source=str(target)
            )
    data = parse_jsonc(text, source=str(target))
    write_validated_config_text(target, text)
    return target.resolve(), data


def persist_reasoning_effort(
    *,
    config_path: Path | None,
    config_data: Mapping[str, Any],
    role: str,
    effort: str,
    source: str | None = None,
) -> tuple[Path | None, dict[str, Any] | None]:
    """Persist ``models.<role>.reasoning_effort`` (skip legacy gateway)."""
    if config_path is None:
        return None, None
    providers = config_data.get("providers")
    has_providers = isinstance(providers, Mapping) and bool(providers)
    if is_legacy_gateway_config(config_data) or not has_providers:
        return None, None
    target, text = _target_for_config(Path(config_path), source)
    text = set_jsonc_path(
        text,
        ["models", role, "reasoning_effort"],
        effort,
        source=str(target),
    )
    data = parse_jsonc(text, source=str(target))
    write_validated_config_text(target, text)
    return target.resolve(), data


def parse_model_selection(
    config: Mapping[str, Any],
    raw: str,
    *,
    active_provider: str | None = None,
) -> tuple[str | None, str]:
    """Resolve ``nomor|provider:id|model-id`` to ``(provider_key, model_id)``."""
    from delta_harness.providers import resolve_all_bindings

    text = str(raw or "").strip()
    if not text:
        raise OnboardingError("model wajib diisi")
    options = resolve_all_bindings(config)
    matched: dict[str, str] | None = None
    if text.isdigit():
        index = int(text)
        if 1 <= index <= len(options):
            matched = options[index - 1]
        else:
            raise OnboardingError(
                f"Model nomor {index} tidak tersedia (1..{len(options)})."
            )
    else:
        for option in options:
            if text in (option["id"], f"{option['provider']}:{option['id']}") or (
                text.startswith(f"{option['provider']}/")
                and text.split("/", 1)[1] == option["id"]
            ):
                matched = option
                break
        if matched is None and ":" in text:
            provider_name, model_id = text.split(":", 1)
            provider_name = provider_name.strip()
            model_id = model_id.strip()
            if not model_id:
                raise OnboardingError("model id tidak boleh kosong")
            providers = config.get("providers")
            if isinstance(providers, Mapping) and providers:
                if provider_name in providers:
                    return provider_name, model_id
                # A free/custom model id may itself contain ':' (e.g.
                # ``qwen/qwen3:free``).  Only a configured provider prefix is
                # treated as ``provider:model``; otherwise keep the full id
                # for the active provider.
            elif provider_name in ("9router", "gateway"):
                return "9router", model_id
    providers = config.get("providers")
    has_providers = isinstance(providers, Mapping) and bool(providers)
    if matched is not None:
        provider_key = matched["provider"] if has_providers else None
        return provider_key, matched["id"]
    if has_providers:
        provider_name = str(active_provider or "").strip()
        if not provider_name or provider_name not in providers:
            provider_name = str(next(iter(providers)))
        if "/" in text:
            prefix, rest = text.split("/", 1)
            if prefix in providers and rest.strip():
                return prefix, rest.strip()
        return provider_name, text
    return None, text


def parse_model_command_args(
    args: str, *, active_lane: str
) -> tuple[str | None, list[str], bool]:
    """Parse ``/model`` role flags and selection in any position."""
    tokens = str(args or "").split()
    roles: list[str] = []
    all_roles = False
    selection_parts: list[str] = []
    index = 0
    while index < len(tokens):
        token = tokens[index]
        lower = token.lower()
        if lower in {"--all", "all", "semua"}:
            all_roles = True
        elif lower in {"--planner", "planner"}:
            if "planner" not in roles:
                roles.append("planner")
        elif lower in {"--executor", "executor"}:
            if "executor" not in roles:
                roles.append("executor")
        elif lower == "--role":
            index += 1
            if index < len(tokens):
                role_value = tokens[index].strip().lower()
                if role_value in {"planner", "executor"}:
                    if role_value not in roles:
                        roles.append(role_value)
                else:
                    raise OnboardingError(
                        "--role harus 'planner' atau 'executor'"
                    )
            else:
                raise OnboardingError("--role membutuhkan planner atau executor")
        elif lower.startswith("--role="):
            role_value = lower.split("=", 1)[1].strip()
            if role_value in {"planner", "executor"}:
                if role_value not in roles:
                    roles.append(role_value)
            else:
                raise OnboardingError("--role harus 'planner' atau 'executor'")
        else:
            selection_parts.append(token)
        index += 1
    if all_roles:
        targets = ["planner", "executor"]
    elif roles:
        targets = roles
    else:
        targets = [active_lane if active_lane in ("planner", "executor") else "executor"]
    selection = " ".join(selection_parts).strip() or None
    return selection, targets, all_roles
