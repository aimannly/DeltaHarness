"""Configuration loader with JSON/JSONC support and a single config source.

Resolution order when no explicit path is given:

1. The nearest project config (``harness.config.jsonc`` or
   ``harness.config.json``) walking up from the start directory.
2. ``~/.delta_harness/config.jsonc`` when no project config exists.
3. The packaged default config.

Sources are never merged: a project config with a missing required field is an
error instead of silently inheriting values from a global/default config.
"""

from __future__ import annotations

import json
import os
import re
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

HARNESS_CONFIG_FILENAME = "harness.config.json"
HARNESS_CONFIG_FILENAMES = ("harness.config.jsonc", "harness.config.json")
GLOBAL_CONFIG_FILENAMES = ("config.jsonc", "config.json")
PACKAGE_DEFAULT_CONFIG = Path(__file__).with_name("default_config.json")

_REQUIRED_TOP_LEVEL_BINDINGS = ("planner", "executor")
_REASONING_EFFORTS = frozenset(
    {"none", "minimal", "low", "medium", "high", "xhigh", "auto"}
)


class ConfigError(ValueError):
    """Raised for an invalid or ambiguous harness configuration."""


@dataclass(frozen=True)
class ResolvedConfig:
    path: Path
    data: dict[str, Any]
    source: str  # "project" | "global" | "package" | "explicit"
    workspace: Path

    @property
    def source_label(self) -> str:
        if self.source == "package":
            return "package-default"
        if self.source == "global":
            return "global (~/.delta_harness/config.jsonc)"
        return self.source


def harness_home() -> Path:
    """Return the global DeltaHarness home directory (``~/.delta_harness``)."""
    override = os.environ.get("DELTA_HARNESS_HOME")
    if override:
        return Path(override).expanduser()
    return Path.home() / ".delta_harness"


def auth_store_path() -> Path:
    return harness_home() / "auth.json"


def _strip_jsonc(text: str, *, source: str) -> str:
    """Replace comments with whitespace while preserving string contents."""
    out: list[str] = []
    i = 0
    length = len(text)
    in_string = False
    quote = ""
    while i < length:
        char = text[i]
        if in_string:
            out.append(char)
            if char == "\\" and i + 1 < length:
                out.append(text[i + 1])
                i += 2
                continue
            if char == quote:
                in_string = False
                quote = ""
            i += 1
            continue
        if char in ('"', "'"):
            # JSON only allows double quotes; still track single quotes so a
            # misplaced apostrophe does not swallow a whole // comment.
            in_string = True
            quote = char
            out.append(char)
            i += 1
            continue
        if char == "/" and i + 1 < length and text[i + 1] == "/":
            while i < length and text[i] not in "\r\n":
                out.append(" ")
                i += 1
            continue
        if char == "/" and i + 1 < length and text[i + 1] == "*":
            out.append("  ")
            i += 2
            closed = False
            while i < length:
                if text[i] == "*" and i + 1 < length and text[i + 1] == "/":
                    out.append("  ")
                    i += 2
                    closed = True
                    break
                out.append("\n" if text[i] in "\r\n" else " ")
                i += 1
            if not closed:
                raise ConfigError(f"{source}: unterminated block comment")
            continue
        out.append(char)
        i += 1
    return "".join(out)


def _strip_trailing_commas(text: str, *, source: str) -> str:
    out: list[str] = []
    i = 0
    length = len(text)
    in_string = False
    quote = ""
    while i < length:
        char = text[i]
        if in_string:
            out.append(char)
            if char == "\\" and i + 1 < length:
                out.append(text[i + 1])
                i += 2
                continue
            if char == quote:
                in_string = False
                quote = ""
            i += 1
            continue
        if char in ('"', "'"):
            in_string = True
            quote = char
            out.append(char)
            i += 1
            continue
        if char == ",":
            j = i + 1
            while j < length and text[j] in " \t\r\n":
                j += 1
            if j < length and text[j] in "}]":
                i += 1
                continue
        out.append(char)
        i += 1
    return "".join(out)


def parse_jsonc(text: str, *, source: str = "<config>") -> dict[str, Any]:
    """Parse JSONC (comments + trailing commas) and return a JSON object.

    Error messages include the source path/line but never echo the file body,
    which could contain literal API keys.
    """
    if not isinstance(text, str):
        raise ConfigError(f"{source}: config content must be text")
    cleaned = text.lstrip("\ufeff")
    without_comments = _strip_jsonc(cleaned, source=source)
    without_commas = _strip_trailing_commas(without_comments, source=source)
    try:
        data = json.loads(without_commas)
    except json.JSONDecodeError as exc:
        raise ConfigError(
            f"{source}: invalid JSON/JSONC: {exc.msg} at line {exc.lineno} "
            f"column {exc.colno}"
        ) from exc
    if not isinstance(data, dict):
        raise ConfigError(f"{source}: top-level value must be a JSON object")
    return data


def _list_project_candidates(directory: Path) -> list[Path]:
    return [directory / name for name in HARNESS_CONFIG_FILENAMES if (directory / name).is_file()]


def _find_project_config(start: Path) -> Path | None:
    current = start.resolve()
    if current.is_file():
        current = current.parent
    for directory in (current, *current.parents):
        candidates = _list_project_candidates(directory)
        if len(candidates) > 1:
            names = ", ".join(path.name for path in candidates)
            raise ConfigError(
                f"ambiguous config in {directory}: found both {names}; "
                "keep only one of harness.config.jsonc / harness.config.json"
            )
        if candidates:
            return candidates[0]
    return None


def _find_global_config() -> Path | None:
    directory = harness_home()
    candidates = [
        directory / name
        for name in GLOBAL_CONFIG_FILENAMES
        if (directory / name).is_file()
    ]
    if len(candidates) > 1:
        names = ", ".join(path.name for path in candidates)
        raise ConfigError(
            f"ambiguous global config in {directory}: found both {names}; "
            "keep only one of config.jsonc / config.json"
        )
    return candidates[0] if candidates else None


def resolve_config(
    path: str | Path | None = None,
    *,
    start: str | Path | None = None,
) -> ResolvedConfig:
    """Resolve exactly one active config source and validate it."""
    if path is not None:
        config_path = Path(path).expanduser()
        if not config_path.is_file():
            raise FileNotFoundError(f"config file not found: {config_path}")
        config_path = config_path.resolve()
        source = "explicit"
        workspace = config_path.parent
    else:
        start_path = Path(start).resolve() if start is not None else Path.cwd().resolve()
        project = _find_project_config(start_path)
        if project is not None:
            config_path = project.resolve()
            source = "project"
            workspace = config_path.parent
        else:
            global_path = _find_global_config()
            if global_path is not None:
                config_path = global_path.resolve()
                source = "global"
                workspace = start_path if start_path.is_dir() else start_path.parent
            else:
                config_path = PACKAGE_DEFAULT_CONFIG.resolve()
                source = "package"
                workspace = start_path if start_path.is_dir() else start_path.parent
    text = config_path.read_text(encoding="utf-8-sig")
    data = parse_jsonc(text, source=str(config_path))
    _validate_config(data, path=config_path)
    return ResolvedConfig(
        path=config_path, data=data, source=source, workspace=workspace
    )


def find_config(start: str | Path | None = None) -> Path | None:
    """Return the active project/global/default config path.

    Kept as a path-returning compatibility helper; callers that need the
    source/workspace metadata should use :func:`resolve_config`.
    """
    return resolve_config(start=start).path


def load_raw_config(path: str | Path) -> dict[str, Any]:
    """Parse a config file without schema validation (internal helpers only)."""
    config_path = Path(path).expanduser()
    if not config_path.is_file():
        raise FileNotFoundError(f"config file not found: {config_path}")
    config_path = config_path.resolve()
    text = config_path.read_text(encoding="utf-8-sig")
    return parse_jsonc(text, source=str(config_path))


def load_config(path: str | Path | None = None) -> dict[str, Any]:
    """Load the single active config (searching project -> global -> package)."""
    return resolve_config(path=path).data


def tui_preferences(config: Mapping[str, Any] | None) -> dict[str, Any]:
    """Return TUI preferences from the single active config (no merging)."""
    theme = "dark"
    if isinstance(config, Mapping):
        section = config.get("tui")
        if isinstance(section, Mapping):
            candidate = str(section.get("theme") or "").strip().lower()
            if candidate in {"dark", "light"}:
                theme = candidate
    return {"theme": theme}


def save_tui_preferences(
    path: str | Path,
    preferences: Mapping[str, Any],
    *,
    source: str = "explicit",
) -> Path:
    """Persist TUI preferences into the active single-source config file.

    A project/global/explicit config is updated in place (only its own ``tui``
    section; no cross-file merge).  When the active config is the packaged
    default, a complete global config is created at
    ``~/.delta_harness/config.json`` from the packaged defaults plus the
    preference so resolution remains single-source.
    """
    target = Path(path).expanduser()
    resolved_target = target.resolve() if target.exists() else target
    is_package = source == "package" or (
        resolved_target == PACKAGE_DEFAULT_CONFIG.resolve()
    )
    if is_package:
        target = harness_home() / "config.json"
        data = parse_jsonc(
            PACKAGE_DEFAULT_CONFIG.read_text(encoding="utf-8-sig"),
            source=str(PACKAGE_DEFAULT_CONFIG),
        )
    else:
        if not target.is_file():
            raise FileNotFoundError(f"config file not found: {target}")
        data = load_raw_config(target)
    section = data.get("tui")
    tui_data = dict(section) if isinstance(section, Mapping) else {}
    for key, value in preferences.items():
        if str(key) == "theme":
            candidate = str(value or "").strip().lower()
            if candidate not in {"dark", "light"}:
                raise ConfigError("tui.theme must be 'dark' or 'light'")
            tui_data["theme"] = candidate
        else:
            tui_data[str(key)] = value
    data["tui"] = tui_data
    _validate_config(data, path=target)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(
        json.dumps(data, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return target.resolve()


# --- Validation --------------------------------------------------------------


def _is_positive_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value > 0


def _require_mapping(value: Any, label: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ConfigError(f"{label} must be an object")
    return value


def validate_url(value: Any, label: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ConfigError(f"{label} is required and must be a non-empty URL")
    text = value.strip()
    parsed = urlparse(text)
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        raise ConfigError(f"{label} must be an http(s) URL, got {text!r}")
    return text


def validate_binding_fields(
    binding: dict[str, Any],
    label: str,
    *,
    require_provider: bool = False,
) -> None:
    if not isinstance(binding, dict):
        raise ConfigError(f"{label} must be an object")
    provider = binding.get("provider")
    if require_provider and (not isinstance(provider, str) or not provider.strip()):
        raise ConfigError(f"{label}.provider is required")
    if provider is not None and (not isinstance(provider, str) or not provider.strip()):
        raise ConfigError(f"{label}.provider must be a non-empty string")
    model_id = binding.get("id")
    if not isinstance(model_id, str) or not model_id.strip():
        raise ConfigError(f"{label}.id is required and must be a non-empty string")
    context_limit = binding.get("context_limit")
    if not _is_positive_int(context_limit):
        raise ConfigError(f"{label}.context_limit is required and must be > 0")
    output_limit = binding.get("output_limit")
    if not _is_positive_int(output_limit):
        raise ConfigError(f"{label}.output_limit is required and must be > 0")
    if int(output_limit) > int(context_limit):
        raise ConfigError(f"{label}.output_limit must be <= context_limit")
    reasoning = binding.get("reasoning_effort")
    if reasoning is not None:
        if not isinstance(reasoning, str) or reasoning.strip().lower() not in _REASONING_EFFORTS:
            raise ConfigError(
                f"{label}.reasoning_effort must be one of "
                f"{', '.join(sorted(_REASONING_EFFORTS))}"
            )
    for key in (
        "price_miss_per_1m",
        "price_hit_per_1m",
        "price_write_per_1m",
        "price_out_per_1m",
    ):
        value = binding.get(key)
        if value is None or value == "":
            continue
        if isinstance(value, bool) or not isinstance(value, (int, float)) or value < 0:
            raise ConfigError(f"{label}.{key} must be a non-negative number or empty")


def _validate_provider_entry(name: str, entry: Any) -> None:
    label = f"providers.{name}"
    if not isinstance(entry, dict):
        raise ConfigError(f"{label} must be an object")
    provider_type = entry.get("type")
    if provider_type is not None and provider_type not in {
        "openai-compatible",
        "anthropic",
    }:
        raise ConfigError(
            f"{label}.type must be 'openai-compatible' or 'anthropic'"
        )
    # A preset may fill type/base_url; actual resolution/validation lives in
    # providers.py, but custom/bare entries must still be explicit here.
    if provider_type is None and not entry.get("preset"):
        raise ConfigError(f"{label}.type is required")
    if entry.get("base_url") is not None:
        validate_url(entry.get("base_url"), f"{label}.base_url")
    elif not entry.get("preset"):
        raise ConfigError(f"{label}.base_url is required")


def _validate_config(data: dict[str, Any], *, path: Path) -> None:
    source = str(path)
    if not isinstance(data, dict):
        raise ConfigError(f"{source}: config must be a JSON object")
    models = data.get("models")
    if not isinstance(models, dict):
        raise ConfigError(f"{source}: missing required field: models")
    for role in _REQUIRED_TOP_LEVEL_BINDINGS:
        if role not in models:
            raise ConfigError(f"{source}: missing required field: models.{role}")
        validate_binding_fields(
            _require_mapping(models.get(role), f"models.{role}"),
            f"models.{role}",
            require_provider=False,
        )
    providers = data.get("providers")
    gateway = data.get("gateway")
    if providers is None and gateway is None:
        raise ConfigError(
            f"{source}: missing required field: gateway (or providers)"
        )
    if gateway is not None:
        if not isinstance(gateway, dict):
            raise ConfigError(f"{source}: gateway must be an object")
        validate_url(gateway.get("base_url"), "gateway.base_url")
    if providers is not None:
        if not isinstance(providers, dict) or not providers:
            raise ConfigError(f"{source}: providers must be a non-empty object")
        for name, entry in providers.items():
            _validate_provider_entry(str(name), entry)
        for role in _REQUIRED_TOP_LEVEL_BINDINGS:
            binding = models[role]
            validate_binding_fields(binding, f"models.{role}", require_provider=True)
            provider_name = str(binding.get("provider"))
            if provider_name not in providers:
                raise ConfigError(
                    f"{source}: models.{role}.provider references unknown "
                    f"provider {provider_name!r}"
                )
            fallback = binding.get("fallback")
            if isinstance(fallback, dict):
                fb_provider = fallback.get("provider")
                if not isinstance(fb_provider, str) or fb_provider not in providers:
                    raise ConfigError(
                        f"{source}: models.{role}.fallback.provider must reference "
                        "a configured provider"
                    )
                if not isinstance(fallback.get("id"), str) or not fallback["id"].strip():
                    raise ConfigError(
                        f"{source}: models.{role}.fallback.id is required"
                    )
            elif fallback is not None and not isinstance(fallback, str):
                raise ConfigError(
                    f"{source}: models.{role}.fallback must be a string or object"
                )
    else:
        for role in _REQUIRED_TOP_LEVEL_BINDINGS:
            binding = models[role]
            provider_name = binding.get("provider")
            if provider_name not in (None, "9router", "gateway"):
                raise ConfigError(
                    f"{source}: models.{role}.provider {provider_name!r} requires "
                    "a providers section"
                )
    worker_free = models.get("worker_free")
    if worker_free is not None:
        if not isinstance(worker_free, list):
            raise ConfigError(f"{source}: models.worker_free must be a list")
        for index, item in enumerate(worker_free):
            if isinstance(item, str):
                if not item.strip():
                    raise ConfigError(
                        f"{source}: models.worker_free[{index}] must not be empty"
                    )
            elif isinstance(item, dict):
                validate_binding_fields(
                    item, f"models.worker_free[{index}]", require_provider=False
                )
            else:
                raise ConfigError(
                    f"{source}: models.worker_free[{index}] must be a string or object"
                )
    for section in ("ledger", "runtime", "guard", "memory", "planner_executor", "tool_output", "vault", "tui"):
        value = data.get(section)
        if value is not None and not isinstance(value, dict):
            raise ConfigError(f"{source}: {section} must be an object")
    tui_section = data.get("tui")
    if isinstance(tui_section, dict):
        theme = tui_section.get("theme")
        if theme is not None and (
            not isinstance(theme, str) or theme.strip().lower() not in {"dark", "light"}
        ):
            raise ConfigError(f"{source}: tui.theme must be 'dark' or 'light'")
    if providers is not None:
        from delta_harness.providers import validate_providers_config

        validate_providers_config(data, source=source)
