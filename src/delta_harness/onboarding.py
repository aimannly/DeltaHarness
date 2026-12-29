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
    "ConnectResult",
    "OnboardingError",
    "apply_connect_config",
    "choose_model_via_prompt",
    "fetch_provider_models",
    "is_legacy_gateway_config",
    "migrate_legacy_gateway_text",
    "parse_model_command_args",
    "parse_model_selection",
    "persist_model_bindings",
    "resolve_auth_name",
    "resolve_base_url_for_provider",
    "resolve_model_choice",
    "select_provider_name",
]

_AUTH_REF_RE = re.compile(r"^\{auth:([A-Za-z0-9_.-]+)\}$")


class OnboardingError(RuntimeError):
    """Raised for invalid onboarding/migration input or cancelled migration."""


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


def _input_reader(input_fn: Callable[[str], str] | None) -> Callable[[str], str]:
    return input_fn or builtins.input


def _safe_input(prompt: str, input_fn: Callable[[str], str] | None) -> str:
    try:
        return str(_input_reader(input_fn)(prompt) or "")
    except (EOFError, OSError, KeyboardInterrupt):
        return ""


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
    clean = str(raw or "").strip()
    if clean:
        return clean
    out = output_fn or print
    providers = (
        list(config.get("providers", {}).keys())
        if isinstance(config, Mapping)
        and isinstance(config.get("providers"), Mapping)
        and config.get("providers")
        else []
    )
    choices: list[str] = []
    for name in providers:
        choices.append(str(name))
    for name in PROVIDER_PRESETS:
        if name != "custom" and name not in choices:
            choices.append(name)
    if not choices:
        choices = ["openai"]
    out("Provider tersedia:")
    for index, name in enumerate(choices, start=1):
        out(f"  {index}. {name}")
    answer = _safe_input(
        "Pilih provider [nomor|nama] (kosong=default)> ", input_fn
    ).strip()
    if not answer:
        if default_provider and default_provider in choices:
            return default_provider
        return choices[0]
    if answer.isdigit():
        index = int(answer)
        if 1 <= index <= len(choices):
            return choices[index - 1]
        raise OnboardingError(f"Nomor provider {index} tidak tersedia.")
    return answer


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
    for item in raw_items:
        model_id = None
        if isinstance(item, Mapping):
            value = item.get("id") or item.get("name")
            if isinstance(value, str):
                model_id = value.strip()
        elif isinstance(item, str):
            model_id = item.strip()
        if model_id and model_id not in seen:
            seen.add(model_id)
            models.append(model_id)
    return models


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
    resolved_base = validate_url(str(base_url or "").strip(), "base_url")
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
    preset = PROVIDER_PRESETS.get(clean_provider.lower())
    providers_after = data_after_migration.get("providers")
    existing_entry = (
        providers_after.get(clean_provider)
        if isinstance(providers_after, Mapping)
        and isinstance(providers_after.get(clean_provider), Mapping)
        else {}
    )
    protocol = (
        preset.protocol
        if preset is not None
        else str(existing_entry.get("type") or "openai-compatible")
    )
    if preset is not None:
        text = set_jsonc_path(
            text, ["providers", clean_provider, "preset"], preset.name, source=str(target)
        )
    text = set_jsonc_path(
        text, ["providers", clean_provider, "type"], protocol, source=str(target)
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
                if provider_name not in providers:
                    raise OnboardingError(f"provider {provider_name!r} tidak dikenal")
                return provider_name, model_id
            if provider_name not in ("9router", "gateway"):
                raise OnboardingError(f"provider {provider_name!r} tidak dikenal")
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
