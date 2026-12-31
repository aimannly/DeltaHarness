"""Async 9Router adapter (OpenAI-compatible) and usage telemetry (FR-01, FR-05).

The client talks to 9Router (``http://localhost:20128/v1``) using the OpenAI
Chat Completions shape.  It supports non-streaming and streaming responses
(``stream_options.include_usage``), normalizes cache/reasoning token fields
across provider formats, corrects the 9Router ``0.6.3`` prompt buffer, and
records exactly one telemetry row per logical ``request_id`` in
``global_usage.db`` for every outcome (success, retry, fallback, failure).

API keys are read directly from ``os.environ['NINE_ROUTER_API_KEY']`` at
request time and are never logged or written to the usage database.
"""

from __future__ import annotations

import asyncio
import inspect
import json
import math
import os
import time
import uuid
from collections.abc import Callable, Mapping
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import httpx

from delta_harness import cache_ttl, reasoning
from delta_harness.auth import api_key_ref_kind, ensure_host_approval
from delta_harness.compiler.vault import LocalTokenVault, ScrubbedText
from delta_harness.config import ConfigError, load_config
from delta_harness.ledger import db
from delta_harness.providers import ProviderSpec, resolve_provider

__all__ = [
    "API_KEY_ENV",
    "ChatResult",
    "ModelBinding",
    "NineRouterClient",
    "RouterAttemptEvent",
    "RouterError",
    "RouterHTTPError",
    "RouterTimeoutError",
    "RouterTransportError",
    "UsageMetrics",
    "api_key_issue",
    "normalize_usage",
    "resolve_fallback_binding",
    "resolve_model_binding",
]

API_KEY_ENV = "NINE_ROUTER_API_KEY"
DEFAULT_BASE_URL = "http://localhost:20128/v1"
DEFAULT_BUFFER_TOKENS = 2000
DEFAULT_GATEWAY_VERSION = "0.6.3"
DEFAULT_REQUEST_TIMEOUT_SEC = 300.0
DEFAULT_RETRIES = 2
DEFAULT_RETRY_BACKOFF_SEC = 0.5
DEFAULT_WORKER_LIMITS = (120_000, 16_000)
_RETRY_BACKOFF_CAP_SEC = 30.0
_RETRYABLE_STATUS = frozenset({408, 409, 425, 429, 500, 502, 503, 504})


def _config_retry_value(
    config: Mapping[str, Any], key: str
) -> Any:
    """Return a retry setting from router/runtime/gateway config if present."""
    for section in ("router", "runtime", "gateway"):
        mapping = config.get(section)
        if isinstance(mapping, Mapping) and mapping.get(key) is not None:
            return mapping.get(key)
    return None


def api_key_issue(value: str | None) -> str | None:
    """Return a static warning for malformed API keys without exposing the key."""
    if value is None:
        return None
    stripped = value.strip()
    if not stripped:
        return None
    if "<" in stripped or ">" in stripped:
        return (
            "berisi tanda kurung sudut '<' atau '>' (kemungkinan placeholder "
            "contoh README); set key asli tanpa kurung"
        )
    if any(char.isspace() for char in stripped):
        return "mengandung spasi; set key asli tanpa spasi"
    return None


class RouterError(RuntimeError):
    """Base error for provider/9Router calls.

    ``legacy`` defaults to True so direct ``RouterError(\"gateway down\")``
    callers/tests keep the historical ``9Router error:`` wording.  Terminal
    errors (missing/empty key, HTTP 401, insecure http key transport) must not
    be retried or followed by a fallback candidate.
    """

    def __init__(
        self,
        message: str,
        *,
        terminal: bool = False,
        provider: str | None = None,
        legacy: bool = True,
        remediation: str | None = None,
    ) -> None:
        super().__init__(message)
        self.terminal = bool(terminal)
        self.provider = provider
        self.legacy = bool(legacy)
        self.remediation = remediation


class RouterHTTPError(RouterError):
    def __init__(
        self,
        status_code: int,
        message: str,
        *,
        provider: str | None = None,
        legacy: bool = True,
        terminal: bool | None = None,
        remediation: str | None = None,
    ) -> None:
        self.status_code = status_code
        is_terminal = bool(status_code == 401) if terminal is None else bool(terminal)
        prefix = "9Router" if legacy else f"Provider {provider or 'provider'}"
        super().__init__(
            f"{prefix} HTTP {status_code}: {message}",
            terminal=is_terminal,
            provider=provider,
            legacy=legacy,
            remediation=remediation,
        )


class RouterTransportError(RouterError):
    """Network / timeout failure while talking to the provider."""


class RouterTimeoutError(RouterTransportError):
    """The total per-request time budget was exceeded."""


@dataclass(frozen=True)
class RouterAttemptEvent:
    """Retry/fallback notification emitted by :meth:`NineRouterClient.chat`."""

    kind: str
    attempt: int
    model_id: str
    reason: str
    failed_attempt: int | None = None
    failed_model_id: str | None = None


@dataclass(frozen=True)
class ModelBinding:
    role: str
    agent_tier: str
    model_id: str
    provider: str
    context_limit: int = 120_000
    output_limit: int = 16_000
    reasoning_effort: str | None = None
    fallback_model: str | None = None
    currency: str | None = None
    provider_key: str = ""
    protocol: str = "openai-compatible"
    base_url: str = ""
    api_key_ref: str | None = None
    headers: tuple[tuple[str, str], ...] = ()
    prompt_buffer_tokens: int = 0
    gateway_version: str | None = None
    anthropic_version: str | None = None
    prompt_caching: bool = True
    cache_ttl_seconds: int = 300
    cache_ttl_label: str = "5m"
    cache_ttl_api: str = "client_assumed"
    cache_ttl_value: str | None = None
    official_hosts: tuple[str, ...] = ()
    fallback_provider_key: str | None = None


@dataclass(frozen=True)
class UsageMetrics:
    raw_input_tokens: int | None = None
    gateway_buffer_applied: int = 0
    gateway_version: str | None = None
    input_tokens: int | None = None
    cached_tokens: int | None = None
    cache_write_tokens: int | None = None
    reasoning_tokens: int | None = None
    output_tokens: int | None = None
    usage_status: str = "unknown"
    cost_usd_est: float | None = None
    buffer_clamped: bool = False
    t_miss: int | None = None
    cache_ttl_seconds: int | None = None
    cache_ttl_label: str | None = None
    cache_ttl_api: str | None = None
    cache_expires_at: float | None = None
    cache_status: str = "unknown"


@dataclass
class ChatResult:
    request_id: str
    content: str
    model_id: str
    provider: str
    agent_tier: str
    usage: UsageMetrics
    tool_calls: list[dict[str, Any]] | None = None
    finish_reason: str | None = None
    latency_ms: int = 0
    attempts: int = 1
    fallback_used: bool = False
    extra: dict[str, Any] = field(default_factory=dict)

    @property
    def usage_status(self) -> str:
        return self.usage.usage_status

    @property
    def input_tokens(self) -> int | None:
        return self.usage.input_tokens

    @property
    def raw_input_tokens(self) -> int | None:
        return self.usage.raw_input_tokens

    @property
    def gateway_buffer_applied(self) -> int:
        return self.usage.gateway_buffer_applied

    @property
    def cached_tokens(self) -> int | None:
        return self.usage.cached_tokens

    @property
    def cache_write_tokens(self) -> int | None:
        return self.usage.cache_write_tokens

    @property
    def reasoning_tokens(self) -> int | None:
        return self.usage.reasoning_tokens

    @property
    def output_tokens(self) -> int | None:
        return self.usage.output_tokens

    @property
    def t_miss(self) -> int | None:
        return self.usage.t_miss

    @property
    def cost_usd_est(self) -> float | None:
        return self.usage.cost_usd_est

    @property
    def cache_status(self) -> str:
        return self.usage.cache_status

    @property
    def cache_ttl_seconds(self) -> int | None:
        return self.usage.cache_ttl_seconds

    @property
    def cache_ttl_label(self) -> str | None:
        return self.usage.cache_ttl_label

    @property
    def cache_ttl_api(self) -> str | None:
        return self.usage.cache_ttl_api

    @property
    def cache_expires_at(self) -> float | None:
        return self.usage.cache_expires_at


def _provider_for(model_id: str) -> str:
    if "/" in model_id:
        return model_id.split("/", 1)[0] or "unknown"
    return "9router"


def _connect_remediation(provider_key: str) -> str:
    key = str(provider_key or "provider").strip() or "provider"
    return f"Jalankan /connect {key} atau delta-harness connect {key}."


def _extract_payload_error(payload: Mapping[str, Any]) -> Any:
    """Return a truthy provider error value embedded in a 200 JSON payload."""
    if "error" not in payload:
        return None
    error_value = payload.get("error")
    if error_value in (None, "", False):
        return None
    if isinstance(error_value, Mapping):
        message = error_value.get("message") or error_value.get("error")
        if message is None:
            message = json.dumps(
                dict(error_value), ensure_ascii=False, sort_keys=True
            )
        return message
    return error_value


def _is_local_host(host: str) -> bool:
    normalized = str(host or "").strip().lower().rstrip(".")
    return normalized in {"localhost", "127.0.0.1", "::1"} or normalized.endswith(
        ".localhost"
    )


def _load_config(config: Mapping[str, Any] | str | Path | None) -> dict[str, Any]:
    if config is None:
        return load_config()
    if isinstance(config, Mapping):
        return dict(config)
    return load_config(config)


def _has_providers(config: Mapping[str, Any]) -> bool:
    providers = config.get("providers")
    return isinstance(providers, Mapping) and bool(providers)


def _parse_model_ref(
    config: Mapping[str, Any], ref: str, default_provider: str
) -> tuple[str, str]:
    """Parse ``provider:id`` / ``provider/id`` when the prefix is a provider."""
    providers = config.get("providers")
    if not isinstance(providers, Mapping) or not providers:
        return default_provider, ref
    text = str(ref or "").strip()
    for separator in (":", "/"):
        if separator in text:
            prefix, rest = text.split(separator, 1)
            if prefix in providers and rest.strip():
                return str(prefix), rest.strip()
    return default_provider, text


def _find_configured_binding(
    config: Mapping[str, Any], model_id: str
) -> tuple[dict[str, Any], str] | None:
    models = config.get("models", {}) or {}
    if not isinstance(models, Mapping):
        return None
    provider_hint = None
    target_id = model_id
    if ":" in model_id:
        prefix, rest = model_id.split(":", 1)
        if isinstance(config.get("providers"), Mapping) and prefix in (config.get("providers") or {}):
            provider_hint, target_id = prefix, rest
    for role_cfg in models.values():
        if not isinstance(role_cfg, Mapping):
            continue
        if str(role_cfg.get("id") or "") == target_id:
            if provider_hint and str(role_cfg.get("provider") or "") != provider_hint:
                continue
            provider = str(role_cfg.get("provider") or "9router")
            return dict(role_cfg), provider
        fallback = role_cfg.get("fallback")
        if isinstance(fallback, Mapping):
            if str(fallback.get("id") or "") == target_id:
                provider = str(fallback.get("provider") or role_cfg.get("provider") or "9router")
                if not provider_hint or provider == provider_hint:
                    return dict(fallback), provider
    return None


def _make_binding(
    config: Mapping[str, Any],
    *,
    role: str,
    agent_tier: str,
    model_id: str,
    binding_cfg: Mapping[str, Any],
    provider_key: str,
    fallback_model: str | None = None,
    fallback_provider_key: str | None = None,
    legacy_telemetry: bool | None = None,
) -> ModelBinding:
    spec = resolve_provider(config, provider_key)
    has_providers = _has_providers(config)
    if legacy_telemetry is None:
        legacy_telemetry = not has_providers
    provider = _provider_for(model_id) if legacy_telemetry else spec.key
    return ModelBinding(
        role=role,
        agent_tier=agent_tier,
        model_id=model_id,
        provider=provider,
        context_limit=int(binding_cfg.get("context_limit", 120_000)),
        output_limit=int(binding_cfg.get("output_limit", 16_000)),
        reasoning_effort=binding_cfg.get("reasoning_effort"),
        fallback_model=fallback_model,
        currency=binding_cfg.get("currency"),
        provider_key=spec.key,
        protocol=spec.protocol,
        base_url=spec.base_url,
        api_key_ref=spec.api_key_ref,
        headers=spec.headers,
        prompt_buffer_tokens=spec.gateway_prompt_buffer_tokens,
        gateway_version=spec.gateway_version,
        anthropic_version=spec.anthropic_version,
        prompt_caching=spec.prompt_caching,
        cache_ttl_seconds=spec.cache_ttl_seconds,
        cache_ttl_label=spec.cache_ttl_label,
        cache_ttl_api=spec.cache_ttl_api,
        cache_ttl_value=spec.cache_ttl_value,
        official_hosts=spec.official_hosts,
        fallback_provider_key=fallback_provider_key,
    )


def _parse_fallback(
    config: Mapping[str, Any], role_cfg: Mapping[str, Any], fallback: Any
) -> tuple[str, str, dict[str, Any]] | None:
    if not fallback:
        return None
    default_provider = str(role_cfg.get("provider") or "9router")
    if _has_providers(config):
        if isinstance(fallback, Mapping):
            provider_key = str(fallback.get("provider") or default_provider)
            model_id = str(fallback.get("id") or fallback.get("model") or "").strip()
            if not model_id:
                return None
            merged = dict(role_cfg)
            merged.update({k: v for k, v in fallback.items() if k in {
                "context_limit",
                "output_limit",
                "reasoning_effort",
                "currency",
                "price_miss_per_1m",
                "price_hit_per_1m",
                "price_write_per_1m",
                "price_out_per_1m",
            }})
            return provider_key, model_id, merged
        text = str(fallback).strip()
        if not text:
            return None
        provider_key, model_id = _parse_model_ref(config, text, default_provider)
        return provider_key, model_id, dict(role_cfg)
    text = str(fallback).strip()
    return ("9router", text, dict(role_cfg)) if text else None


def _role_cfg_binding(
    config: Mapping[str, Any],
    role: str,
    role_cfg: Mapping[str, Any],
    *,
    tier: str,
    model_id: str | None = None,
    legacy_telemetry: bool | None = None,
) -> ModelBinding:
    has_providers = _has_providers(config)
    default_provider = str(role_cfg.get("provider") or "9router")
    chosen_model = str(model_id or role_cfg.get("id") or "").strip()
    if not chosen_model:
        raise ValueError(f"models.{role}.id is missing in config")
    provider_key = default_provider
    fallback = _parse_fallback(config, role_cfg, role_cfg.get("fallback"))
    fallback_model = None
    fallback_provider = None
    if fallback is not None:
        fallback_provider, fallback_model, _ = fallback
    # Resolve an override that names a configured provider (provider:id or
    # provider/model) or another configured binding/model id.
    if model_id is not None:
        if has_providers:
            provider_candidate, id_candidate = _parse_model_ref(config, chosen_model, default_provider)
            provider_key = provider_candidate
            chosen_model = id_candidate
        else:
            provider_key = "9router"
    return _make_binding(
        config,
        role=role,
        agent_tier=tier,
        model_id=chosen_model,
        binding_cfg=role_cfg,
        provider_key=provider_key,
        fallback_model=fallback_model,
        fallback_provider_key=fallback_provider,
        legacy_telemetry=legacy_telemetry,
    )


def resolve_fallback_binding(
    config: Mapping[str, Any],
    binding: ModelBinding,
    *,
    model_override: str | None = None,
) -> ModelBinding:
    """Resolve a fallback binding preserving the target provider."""
    if model_override is not None:
        model_id = str(model_override).strip()
        role_cfg = dict(
            (config.get("models", {}) or {}).get(
                "executor" if binding.role != "planner" else "planner", {}
            )
            or {}
        )
        has_providers = _has_providers(config)
        if has_providers:
            provider_key = binding.fallback_provider_key or binding.provider_key or "9router"
            provider_key, model_id = _parse_model_ref(config, model_id, provider_key)
        else:
            provider_key = "9router"
        return _make_binding(
            config,
            role="fallback",
            agent_tier="fallback",
            model_id=model_id,
            binding_cfg=role_cfg,
            provider_key=provider_key,
            legacy_telemetry=not has_providers,
        )
    fallback = binding.fallback_model
    if not fallback:
        raise ValueError("no fallback model configured")
    if _has_providers(config):
        # Recover the fallback config from the owning role.
        role_name = "planner" if binding.role in ("planner", "fallback") and binding.agent_tier == "fallback" else binding.role
        models = config.get("models", {}) or {}
        candidates = []
        for candidate_role in ("planner", "executor"):
            cfg = models.get(candidate_role)
            if isinstance(cfg, Mapping) and str(cfg.get("id") or "") == binding.model_id:
                candidates.append((candidate_role, cfg))
        if not candidates:
            candidates.append((binding.role, models.get(binding.role, {}) or {}))
        role_cfg = candidates[0][1]
        parsed = _parse_fallback(config, role_cfg, role_cfg.get("fallback"))
        if parsed is None:
            raise ValueError("no fallback model configured")
        provider_key, model_id, merged_cfg = parsed
        return _make_binding(
            config,
            role="fallback",
            agent_tier="fallback",
            model_id=model_id,
            binding_cfg=merged_cfg,
            provider_key=provider_key,
            legacy_telemetry=False,
        )
    return _make_binding(
        config,
        role="fallback",
        agent_tier="fallback",
        model_id=str(fallback),
        binding_cfg=dict((config.get("models", {}) or {}).get("executor", {}) or {}),
        provider_key="9router",
        legacy_telemetry=True,
    )


def resolve_model_binding(
    config: Mapping[str, Any],
    role: str = "executor",
    *,
    model_override: str | None = None,
    use_fallback: bool = False,
    provider_override: str | None = None,
    allow_unconfigured: bool = False,
) -> ModelBinding:
    """Map a logical role to a concrete provider/model and limits (FR-01)."""
    models = config.get("models", {})
    normalized = (role or "executor").strip().lower()
    if normalized == "worker":
        normalized = "worker_free"
    has_providers = _has_providers(config)

    if normalized == "fallback":
        models_cfg = models if isinstance(models, Mapping) else {}
        base_role = "executor"
        base_cfg = models_cfg.get(base_role)
        if not isinstance(base_cfg, Mapping) or not base_cfg.get("id"):
            raise ValueError(f"models.{base_role}.id is missing in config")
        parsed = _parse_fallback(config, base_cfg, base_cfg.get("fallback"))
        if parsed is None:
            raise ValueError(f"models.{base_role}.fallback is not configured")
        provider_key, fallback_id, merged_cfg = parsed
        if model_override:
            fallback_id = str(model_override)
            if has_providers:
                provider_key, fallback_id = _parse_model_ref(config, fallback_id, provider_key)
        return _make_binding(
            config,
            role="fallback",
            agent_tier="fallback",
            model_id=fallback_id,
            binding_cfg=merged_cfg,
            provider_key=provider_key,
            legacy_telemetry=not has_providers,
        )

    if normalized == "worker_free":
        free_models = list(models.get("worker_free") or [])
        if model_override:
            model_id = model_override
            provider_key = "9router"
            if has_providers:
                provider_key, model_id = _parse_model_ref(config, model_id, "9router")
            entry_cfg: Mapping[str, Any] = {
                "context_limit": DEFAULT_WORKER_LIMITS[0],
                "output_limit": DEFAULT_WORKER_LIMITS[1],
            }
            if isinstance(config.get("models"), Mapping):
                for item in free_models:
                    if isinstance(item, Mapping) and str(item.get("id") or "") == model_id:
                        entry_cfg = dict(item)
                        provider_key = str(item.get("provider") or provider_key)
                        break
            return _make_binding(
                config,
                role="worker_free",
                agent_tier="worker_free",
                model_id=model_id,
                binding_cfg=entry_cfg,
                provider_key=provider_key,
                legacy_telemetry=not has_providers,
            )
        if not free_models:
            raise ValueError("models.worker_free is empty in config")
        first = free_models[0]
        if isinstance(first, Mapping):
            model_id = str(first.get("id") or "").strip()
            if not model_id:
                raise ValueError("models.worker_free[0].id is missing in config")
            provider_key = str(first.get("provider") or "9router")
            entry_cfg = dict(first)
        else:
            model_id = str(first)
            provider_key = "9router"
            if has_providers:
                provider_key, model_id = _parse_model_ref(config, model_id, "9router")
            entry_cfg = {
                "context_limit": DEFAULT_WORKER_LIMITS[0],
                "output_limit": DEFAULT_WORKER_LIMITS[1],
            }
        return _make_binding(
            config,
            role="worker_free",
            agent_tier="worker_free",
            model_id=model_id,
            binding_cfg=entry_cfg,
            provider_key=provider_key,
            legacy_telemetry=not has_providers,
        )

    if normalized not in ("planner", "executor", "subagent"):
        raise ValueError(f"unknown model role: {role!r}")

    base_role = "executor" if normalized == "subagent" else normalized
    role_cfg = models.get(base_role)
    if not isinstance(role_cfg, Mapping):
        raise ValueError(f"models.{base_role}.id is missing in config")
    if not str(role_cfg.get("id") or "").strip() and not model_override:
        if allow_unconfigured:
            return ModelBinding(
                role=base_role,
                agent_tier="subagent" if normalized == "subagent" else base_role,
                model_id="",
                provider="",
                context_limit=int(role_cfg.get("context_limit", 120_000)),
                output_limit=int(role_cfg.get("output_limit", 16_000)),
                reasoning_effort=role_cfg.get("reasoning_effort"),
                currency=role_cfg.get("currency"),
                provider_key="",
                base_url="",
            )
        raise ValueError(f"models.{base_role}.id is missing in config")
    tier = "subagent" if normalized == "subagent" else normalized
    override_cfg: Mapping[str, Any] | None = None
    override_provider: str | None = None
    if model_override:
        found = _find_configured_binding(config, str(model_override)) if has_providers else None
        if found is not None:
            override_cfg, override_provider = found
    if use_fallback:
        parsed = _parse_fallback(config, role_cfg, role_cfg.get("fallback"))
        if parsed is None:
            raise ValueError(f"models.{base_role}.fallback is not configured")
        provider_key, fallback_id, merged_cfg = parsed
        if model_override:
            fallback_id = str(model_override)
            if has_providers:
                provider_key, fallback_id = _parse_model_ref(
                    config, fallback_id, provider_key
                )
        return _make_binding(
            config,
            role="fallback",
            agent_tier="fallback",
            model_id=fallback_id,
            binding_cfg=merged_cfg,
            provider_key=provider_key,
            legacy_telemetry=not has_providers,
        )
    if provider_override:
        override_cfg_map = dict(role_cfg)
        override_cfg_map["provider"] = provider_override
        chosen = str(model_override or role_cfg.get("id") or "").strip()
        if not chosen:
            raise ValueError(f"models.{base_role}.id is missing in config")
        return _make_binding(
            config,
            role=base_role,
            agent_tier=tier,
            model_id=chosen,
            binding_cfg=override_cfg_map,
            provider_key=provider_override,
            fallback_model=(
                str(role_cfg.get("fallback"))
                if isinstance(role_cfg.get("fallback"), str)
                else None
            ),
            legacy_telemetry=not has_providers,
        )
    if override_cfg is not None:
        chosen_model = str(override_cfg.get("id") or model_override)
        return _role_cfg_binding(
            config,
            base_role,
            override_cfg,
            tier=tier,
            model_id=chosen_model,
            legacy_telemetry=not has_providers,
        )
    return _role_cfg_binding(
        config,
        base_role,
        role_cfg,
        tier=tier,
        model_id=model_override,
        legacy_telemetry=not has_providers,
    )


# --- Usage normalization -----------------------------------------------------


def _as_int(value: Any) -> int | None:
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return int(value)
    if isinstance(value, str):
        try:
            return int(value.strip())
        except ValueError:
            return None
    return None


def _first_int(*values: Any) -> int | None:
    for value in values:
        parsed = _as_int(value)
        if parsed is not None:
            return parsed
    return None


def _nested_int(usage: Mapping[str, Any], container: str, key: str) -> int | None:
    nested = usage.get(container)
    if isinstance(nested, Mapping):
        return _as_int(nested.get(key))
    return None


def normalize_usage(
    raw_usage: Mapping[str, Any] | None,
    *,
    buffer_tokens: int = DEFAULT_BUFFER_TOKENS,
    gateway_version: str | None = DEFAULT_GATEWAY_VERSION,
    protocol: str | None = None,
) -> UsageMetrics:
    """Normalize provider usage fields and correct the prompt buffer.

    ``raw_input_tokens`` is what the gateway reports (already inflated by the
    9Router prompt buffer).  ``gateway_buffer_applied`` is the actual buffer
    subtracted, clamped so ``input_tokens`` can never become negative.  Missing
    or incomplete usage yields ``NULL`` token fields and ``usage_status``
    ``"unknown"`` instead of zeroes.  ``cost_usd_est`` stays ``None`` until a
    USD conversion rate exists (config prices are in IDR).

    Anthropic native usage reports ``input_tokens`` as uncached input only;
    total input is ``input_tokens + cache_read_input_tokens +
    cache_creation_input_tokens``.  Passing ``protocol="anthropic"`` applies
    that normalization without changing the legacy generic behavior.
    """
    if not raw_usage:
        return UsageMetrics(usage_status="unknown", cost_usd_est=None)

    if protocol == "anthropic":
        anthropic_input = _as_int(raw_usage.get("input_tokens"))
        anthropic_output = _as_int(
            raw_usage.get("output_tokens", raw_usage.get("completion_tokens"))
        )
        cache_read_value = _as_int(raw_usage.get("cache_read_input_tokens"))
        cache_create_value = _as_int(raw_usage.get("cache_creation_input_tokens"))
        if anthropic_input is None or anthropic_output is None:
            return UsageMetrics(usage_status="unknown", cost_usd_est=None)
        cached_total = max(0, int(cache_read_value or 0))
        cache_write_total = max(0, int(cache_create_value or 0))
        total_input = max(0, int(anthropic_input)) + cached_total + cache_write_total
        raw_input = total_input
        output = anthropic_output
        buffer = max(0, int(buffer_tokens))
        buffer_applied = min(buffer, max(0, raw_input))
        clamped = 0 < raw_input < buffer
        input_tokens = max(0, raw_input - buffer_applied)
        # Keep cache buckets within the corrected total input so the cache
        # ratio (cached_tokens / input_tokens) can never exceed the provider
        # reported total even when a gateway buffer is configured.
        cached: int | None = min(cached_total, input_tokens)
        cache_write: int | None = min(
            cache_write_total, max(0, input_tokens - cached)
        )
        reasoning = _first_int(
            _nested_int(raw_usage, "completion_tokens_details", "reasoning_tokens"),
            _nested_int(raw_usage, "output_tokens_details", "reasoning_tokens"),
            raw_usage.get("reasoning_tokens"),
        )
        t_miss = max(0, input_tokens - cached - cache_write)
        return UsageMetrics(
            raw_input_tokens=raw_input,
            gateway_buffer_applied=buffer_applied,
            gateway_version=gateway_version,
            input_tokens=input_tokens,
            cached_tokens=cached,
            cache_write_tokens=cache_write,
            reasoning_tokens=reasoning,
            output_tokens=output,
            usage_status="exact",
            cost_usd_est=None,
            buffer_clamped=clamped,
            t_miss=t_miss,
        )

    raw_input = _first_int(
        raw_usage.get("raw_input_tokens"),
        raw_usage.get("prompt_tokens"),
        raw_usage.get("input_tokens"),
    )
    output = _first_int(
        raw_usage.get("completion_tokens"), raw_usage.get("output_tokens")
    )
    if raw_input is None or output is None:
        return UsageMetrics(usage_status="unknown", cost_usd_est=None)

    buffer = max(0, int(buffer_tokens))
    buffer_applied = min(buffer, max(0, raw_input))
    clamped = 0 < raw_input < buffer
    input_tokens = max(0, raw_input - buffer_applied)

    cached = _first_int(
        _nested_int(raw_usage, "prompt_tokens_details", "cached_tokens"),
        _nested_int(raw_usage, "input_tokens_details", "cached_tokens"),
        raw_usage.get("prompt_cache_hit_tokens"),
        raw_usage.get("cache_read_input_tokens"),
        raw_usage.get("cached_tokens"),
    )
    cache_write = _first_int(
        raw_usage.get("cache_creation_input_tokens"),
        raw_usage.get("cache_write_tokens"),
        raw_usage.get("prompt_cache_write_tokens"),
        _nested_int(raw_usage, "prompt_tokens_details", "cache_write_tokens"),
        _nested_int(raw_usage, "prompt_tokens_details", "cache_creation_tokens"),
    )
    reasoning = _first_int(
        _nested_int(raw_usage, "completion_tokens_details", "reasoning_tokens"),
        _nested_int(raw_usage, "output_tokens_details", "reasoning_tokens"),
        raw_usage.get("reasoning_tokens"),
    )

    t_miss = max(0, input_tokens - (cached or 0) - (cache_write or 0))
    return UsageMetrics(
        raw_input_tokens=raw_input,
        gateway_buffer_applied=buffer_applied,
        gateway_version=gateway_version,
        input_tokens=input_tokens,
        cached_tokens=cached,
        cache_write_tokens=cache_write,
        reasoning_tokens=reasoning,
        output_tokens=output,
        usage_status="exact",
        cost_usd_est=None,
        buffer_clamped=clamped,
        t_miss=t_miss,
    )


# --- Payload helpers ---------------------------------------------------------


def _scrub_value(value: Any, vault: LocalTokenVault) -> Any:
    if isinstance(value, str):
        return vault.scrub(value).text
    if isinstance(value, list):
        return [_scrub_value(item, vault) for item in value]
    if isinstance(value, dict):
        return {key: _scrub_value(item, vault) for key, item in value.items()}
    return value


def _scrub_messages(
    messages: list[dict[str, Any]], vault: LocalTokenVault
) -> list[dict[str, Any]]:
    return [vault.scrub_message(dict(message)) for message in messages]


def _normalize_tool_calls(raw: Any) -> list[dict[str, Any]] | None:
    if not isinstance(raw, list) or not raw:
        return None
    result: list[dict[str, Any]] = []
    for item in raw:
        if not isinstance(item, Mapping):
            continue
        function = item.get("function") if isinstance(item.get("function"), Mapping) else {}
        result.append(
            {
                "id": item.get("id"),
                "type": item.get("type", "function"),
                "function": {
                    "name": function.get("name"),
                    "arguments": function.get("arguments"),
                },
            }
        )
    return result or None


class NineRouterClient:
    """Async OpenAI-compatible client for the local 9Router gateway."""

    def __init__(
        self,
        config: Mapping[str, Any] | str | Path | None = None,
        *,
        base_url: str | None = None,
        timeout_sec: float | None = None,
        request_timeout_sec: float | None = None,
        total_timeout_sec: float | None = None,
        gateway_version: str | None = None,
        buffer_tokens: int | None = None,
        usage_db_path: str | Path | None = None,
        vault: LocalTokenVault | None = None,
        client: httpx.AsyncClient | None = None,
        transport: httpx.AsyncBaseTransport | None = None,
        session_id: str = "session-1",
        project_hash: str = "project",
        execution_mode: str = "coding",
        max_retries: int | None = None,
        retry_backoff_sec: float | None = None,
        on_attempt_event: Callable[[RouterAttemptEvent], Any] | None = None,
        workspace: str | Path | None = None,
        interactive: bool = False,
        confirm_fn: Any | None = None,
        auth_store_path_override: str | Path | None = None,
        allow_insecure_host_keys: bool = False,
    ) -> None:
        self._base_url_override = base_url
        self._timeout_sec_override = timeout_sec
        self._request_timeout_sec_override = (
            request_timeout_sec
            if request_timeout_sec is not None
            else total_timeout_sec
        )
        self._gateway_version_override = gateway_version
        self._buffer_tokens_override = buffer_tokens
        self._max_retries_override = max_retries
        self._retry_backoff_override = retry_backoff_sec
        self._known_keys: set[str] = set()
        self.vault = vault or LocalTokenVault()
        self._apply_config(config)
        self.usage_db_path = Path(usage_db_path) if usage_db_path is not None else None
        self._client = client
        self._transport = transport
        self.session_id = session_id
        self.project_hash = project_hash
        self.execution_mode = execution_mode
        self.on_attempt_event = on_attempt_event
        workspace_value = workspace
        runtime = self.config.get("runtime", {}) or {}
        if workspace_value is None:
            raw_runtime_workspace = runtime.get("workspace") if isinstance(runtime, Mapping) else None
            if raw_runtime_workspace:
                workspace_value = Path(str(raw_runtime_workspace))
        self.workspace = Path(workspace_value).resolve() if workspace_value is not None else Path.cwd()
        self.interactive = bool(interactive)
        self.confirm_fn = confirm_fn
        self._auth_store_override = auth_store_path_override
        self._allow_insecure_host_keys = bool(allow_insecure_host_keys)
        self._usage_db_initialized = False
        self._binding_buffer_overrides: dict[str, int] = {}
        self._register_configured_provider_keys()

    def _register_configured_provider_keys(self) -> None:
        """Pre-register all user-owned provider keys for error/telemetry scrubbing."""
        try:
            from delta_harness.auth import register_config_secrets

            register_config_secrets(self.config, self.vault)
            providers = self.config.get("providers")
            if isinstance(providers, Mapping) and providers:
                from delta_harness.auth import resolve_api_key_ref
                from delta_harness.providers import resolve_provider

                for name in providers:
                    try:
                        spec = resolve_provider(self.config, str(name))
                        value = resolve_api_key_ref(
                            spec.api_key_ref, base_url=spec.base_url
                        )
                    except Exception:
                        continue
                    if value:
                        self._known_keys.add(value)
            else:
                legacy = os.environ.get(API_KEY_ENV)
                if legacy and legacy.strip():
                    self._known_keys.add(legacy.strip())
                    self._known_keys.add(legacy)
        except Exception:
            pass

    def _apply_config(self, config: Mapping[str, Any] | str | Path | None) -> None:
        """Refresh every config-derived field without touching live transports."""
        self.config = _load_config(config)
        gateway = self.config.get("gateway", {}) or {}
        runtime = self.config.get("runtime", {}) or {}
        try:
            default_provider = resolve_provider(self.config)
        except Exception:
            default_provider = ProviderSpec(
                key="9router",
                preset="9router",
                protocol="openai-compatible",
                base_url=str(gateway.get("base_url") or DEFAULT_BASE_URL).rstrip("/"),
                api_key_ref="{env:NINE_ROUTER_API_KEY}",
                gateway_prompt_buffer_tokens=DEFAULT_BUFFER_TOKENS,
                gateway_version=DEFAULT_GATEWAY_VERSION,
                official_hosts=("localhost", "127.0.0.1", "::1"),
                legacy_gateway=True,
            )
        base_url_value = self._base_url_override
        if not base_url_value:
            base_url_value = (
                default_provider.base_url
                or gateway.get("base_url")
                or DEFAULT_BASE_URL
            )
        self.base_url = str(base_url_value).rstrip("/")
        self.timeout_sec = float(
            self._timeout_sec_override
            if self._timeout_sec_override is not None
            else gateway.get("timeout_sec", 120)
        )
        if self._request_timeout_sec_override is not None:
            raw_total_timeout: Any = self._request_timeout_sec_override
        else:
            raw_total_timeout = gateway.get("request_timeout_sec")
            if raw_total_timeout is None:
                raw_total_timeout = gateway.get("total_timeout_sec")
            if raw_total_timeout is None:
                runtime_cfg = self.config.get("runtime", {}) or {}
                raw_total_timeout = runtime_cfg.get("request_timeout_sec")
            if raw_total_timeout is None:
                raw_total_timeout = self.config.get("request_timeout_sec")
            if raw_total_timeout is None:
                raw_total_timeout = gateway.get(
                    "total_request_timeout_sec", DEFAULT_REQUEST_TIMEOUT_SEC
                )
        parsed_total_timeout: float | None
        if raw_total_timeout is None:
            parsed_total_timeout = None
        else:
            parsed_total_timeout = float(raw_total_timeout)
            if parsed_total_timeout <= 0:
                parsed_total_timeout = None
        self.request_timeout_sec = parsed_total_timeout
        self.total_timeout_sec = parsed_total_timeout
        self.gateway_version = str(
            self._gateway_version_override
            if self._gateway_version_override is not None
            else default_provider.gateway_version
            or gateway.get("version", DEFAULT_GATEWAY_VERSION)
        )
        if self._buffer_tokens_override is not None:
            resolved_buffer = int(self._buffer_tokens_override)
        elif isinstance(self.config.get("providers"), Mapping) and self.config.get("providers"):
            resolved_buffer = int(default_provider.gateway_prompt_buffer_tokens)
        else:
            resolved_buffer = int(
                runtime.get("gateway_prompt_buffer_tokens", DEFAULT_BUFFER_TOKENS)
            )
        self.buffer_tokens = resolved_buffer
        raw_retries = (
            self._max_retries_override
            if self._max_retries_override is not None
            else _config_retry_value(self.config, "max_retries")
        )
        if raw_retries is None:
            raw_retries = DEFAULT_RETRIES
        try:
            if isinstance(raw_retries, bool) or int(raw_retries) < 0:
                raise ValueError
            resolved_retries = int(raw_retries)
        except (TypeError, ValueError) as exc:
            raise ConfigError(
                "max_retries must be a non-negative integer"
            ) from exc
        raw_backoff = (
            self._retry_backoff_override
            if self._retry_backoff_override is not None
            else _config_retry_value(self.config, "retry_backoff_sec")
        )
        if raw_backoff is None:
            raw_backoff = DEFAULT_RETRY_BACKOFF_SEC
        try:
            if isinstance(raw_backoff, bool):
                raise ValueError
            resolved_backoff = float(raw_backoff)
            if resolved_backoff < 0 or not math.isfinite(resolved_backoff):
                raise ValueError
        except (TypeError, ValueError) as exc:
            raise ConfigError(
                "retry_backoff_sec must be a non-negative finite number"
            ) from exc
        self.max_retries = resolved_retries
        self.retry_backoff_sec = resolved_backoff

    def reload_config(self, config: Mapping[str, Any] | str | Path | None) -> None:
        """Reload config/bindings while preserving transports and callbacks."""
        self._apply_config(config)
        self._register_configured_provider_keys()

    # --- Public helpers ---------------------------------------------------

    def resolve(self, role: str = "executor", *, use_fallback: bool = False) -> ModelBinding:
        return resolve_model_binding(self.config, role, use_fallback=use_fallback)

    def default_binding(self) -> ModelBinding:
        role = str(
            (self.config.get("models", {}) or {}).get(
                "default_single_lane_role", "executor"
            )
        )
        return self.resolve(role)

    def _spec_for_binding(self, binding: ModelBinding) -> ProviderSpec:
        try:
            return resolve_provider(self.config, binding.provider_key or None)
        except Exception:
            return ProviderSpec(
                key=binding.provider_key or "9router",
                preset=None,
                protocol=binding.protocol or "openai-compatible",
                base_url=(binding.base_url or self.base_url).rstrip("/"),
                api_key_ref=binding.api_key_ref,
                headers=binding.headers,
                gateway_prompt_buffer_tokens=int(binding.prompt_buffer_tokens),
                gateway_version=binding.gateway_version,
                anthropic_version=binding.anthropic_version,
                prompt_caching=binding.prompt_caching,
                cache_ttl_seconds=binding.cache_ttl_seconds,
                cache_ttl_label=binding.cache_ttl_label,
                cache_ttl_api=binding.cache_ttl_api,
                cache_ttl_value=binding.cache_ttl_value,
                official_hosts=binding.official_hosts,
                legacy_gateway=not _has_providers(self.config),
            )

    def reasoning_capabilities_for_binding(
        self, binding: ModelBinding
    ) -> reasoning.ReasoningCapabilities:
        spec = self._spec_for_binding(binding)
        return reasoning.resolve_reasoning_capabilities(
            provider_preset=spec.preset,
            model_id=binding.model_id,
            protocol=spec.protocol,
            legacy_gateway=spec.legacy_gateway,
        )

    def reasoning_plan_for_binding(
        self,
        binding: ModelBinding,
        reasoning_effort: str | None = None,
    ) -> reasoning.ReasoningPlan:
        requested = (
            binding.reasoning_effort
            if reasoning_effort is None
            else reasoning_effort
        )
        caps = self.reasoning_capabilities_for_binding(binding)
        return reasoning.plan_reasoning(
            requested, caps, model_id=binding.model_id
        )

    def _apply_reasoning_fields(
        self,
        body: dict[str, Any],
        binding: ModelBinding,
        reasoning_effort: str | None,
    ) -> None:
        plan = self.reasoning_plan_for_binding(binding, reasoning_effort)
        for key, value in plan.fields.items():
            existing = body.get(key)
            if isinstance(existing, Mapping) and isinstance(value, Mapping):
                merged = dict(existing)
                merged.update(value)
                body[key] = merged
            else:
                body[key] = value

    def _buffer_for_binding(self, binding: ModelBinding) -> int:
        if self._buffer_tokens_override is not None:
            return int(self._buffer_tokens_override)
        return int(binding.prompt_buffer_tokens)

    def _gateway_version_for_binding(self, binding: ModelBinding) -> str | None:
        if self._gateway_version_override is not None:
            return str(self._gateway_version_override)
        if binding.gateway_version is not None:
            return str(binding.gateway_version)
        return self.gateway_version

    def _api_key_legacy(self) -> str | None:
        value = os.environ.get(API_KEY_ENV)
        if value is None:
            return None
        value = value.strip()
        if not value:
            return None
        issue = api_key_issue(value)
        if issue is not None:
            raise RouterError(f"{API_KEY_ENV} {issue}.")
        self._remember_key(value)
        return value

    def _remember_key(self, value: str | None) -> None:
        if not value:
            return
        self._known_keys.add(value)
        try:
            self.vault.register_secret(value)
        except Exception:
            pass

    def _provider_key_error(
        self,
        spec: ProviderSpec,
        message: str,
        *,
        remediation: bool = True,
    ) -> RouterError:
        text = self._safe_error(message)
        hint = (
            _connect_remediation(spec.key)
            if remediation and not spec.legacy_gateway
            else None
        )
        if hint and hint not in text:
            text = f"{text} {hint}"
        return RouterError(
            text,
            terminal=True,
            provider=spec.key,
            legacy=spec.legacy_gateway,
            remediation=hint,
        )

    def _resolve_api_key_for_spec(self, spec: ProviderSpec) -> str | None:
        ref = spec.api_key_ref
        if ref is None:
            if spec.legacy_gateway:
                return self._api_key_legacy()
            return None
        text = str(ref).strip()
        if not text:
            if spec.legacy_gateway:
                return None
            raise self._provider_key_error(
                spec,
                f"Provider {spec.key} tidak memiliki API key (kosong).",
            )
        if text.startswith("{env:") and text.endswith("}"):
            name = text[5:-1].strip()
            value = os.environ.get(name)
            if value is None or not value.strip():
                if spec.legacy_gateway and name == API_KEY_ENV:
                    return None
                raise self._provider_key_error(
                    spec,
                    f"Provider {spec.key} tidak memiliki API key: env {name} "
                    "kosong atau tidak ditemukan.",
                )
            value = value.strip()
            issue = api_key_issue(value)
            if issue is not None:
                if spec.legacy_gateway:
                    raise RouterError(
                        f"{name} {issue}.",
                        terminal=True,
                        provider=spec.key,
                        legacy=True,
                    )
                raise self._provider_key_error(
                    spec, f"Provider {spec.key}: {name} {issue}."
                )
            self._remember_key(value)
            return value
        if text.startswith("{auth:") and text.endswith("}"):
            name = text[6:-1].strip()
            try:
                from delta_harness.auth import resolve_auth_entry

                value = resolve_auth_entry(name, spec.base_url)
            except Exception as exc:
                raise self._provider_key_error(
                    spec,
                    f"Provider {spec.key}: auth {name!r} gagal dipakai: "
                    f"{self._safe_error(str(exc))}",
                ) from exc
            issue = api_key_issue(value)
            if issue is not None:
                raise self._provider_key_error(
                    spec,
                    f"Provider {spec.key}: auth {name!r} {issue}.",
                )
            self._remember_key(value)
            return value
        issue = api_key_issue(text)
        if issue is not None:
            raise self._provider_key_error(
                spec, f"{spec.key} API key {issue}."
            )
        self._remember_key(text)
        return text

    def _api_key(self) -> str | None:
        # Backwards-compatible legacy accessor.
        return self._api_key_legacy()

    async def aclose(self) -> None:
        """Release any persistent resources held by the client."""
        return None

    # --- Transport --------------------------------------------------------

    @asynccontextmanager
    async def _http(self):
        if self._client is not None:
            yield self._client
            return
        async with httpx.AsyncClient(
            timeout=self.timeout_sec, transport=self._transport
        ) as client:
            yield client

    def _headers(
        self,
        spec: ProviderSpec | None = None,
        key: str | None = None,
    ) -> dict[str, str]:
        provider = spec or ProviderSpec(
            key="9router",
            preset="9router",
            protocol="openai-compatible",
            base_url=self.base_url,
            api_key_ref="{env:NINE_ROUTER_API_KEY}",
            legacy_gateway=not _has_providers(self.config),
        )
        headers = {"Content-Type": "application/json", "Accept": "application/json"}
        headers.update(provider.headers_dict)
        if key:
            if provider.protocol == "anthropic":
                headers["x-api-key"] = key
                headers["anthropic-version"] = (
                    provider.anthropic_version or "2023-06-01"
                )
            else:
                headers["Authorization"] = f"Bearer {key}"
        elif provider.protocol == "anthropic":
            headers["anthropic-version"] = provider.anthropic_version or "2023-06-01"
        return headers

    def _endpoint_url(self, spec: ProviderSpec) -> str:
        base = (spec.base_url or self.base_url).rstrip("/")
        if spec.protocol == "anthropic":
            if base.endswith("/v1"):
                return f"{base}/messages"
            return f"{base}/v1/messages"
        return f"{base}/chat/completions"

    def _provider_label(self, spec: ProviderSpec) -> str:
        return "9Router" if spec.legacy_gateway else f"Provider {spec.key}"

    def _raise_http_error(
        self, spec: ProviderSpec, status_code: int, body: str
    ) -> None:
        message = self._safe_error(body)[:500]
        remediation: str | None = None
        if not spec.legacy_gateway and status_code == 401:
            remediation = _connect_remediation(spec.key)
            if remediation not in message:
                message = f"{message} {remediation}".strip()
        raise RouterHTTPError(
            status_code,
            message,
            provider=spec.key,
            legacy=spec.legacy_gateway,
            remediation=remediation,
        )

    @staticmethod
    def _anthropic_messages(
        messages: list[dict[str, Any]]
    ) -> tuple[str, list[dict[str, Any]]]:
        system_parts: list[str] = []
        converted: list[dict[str, Any]] = []

        def as_blocks(value: Any) -> list[dict[str, Any]]:
            if isinstance(value, str):
                return [{"type": "text", "text": value}] if value else []
            if isinstance(value, list):
                return [dict(item) for item in value if isinstance(item, Mapping)]
            return []

        def append_message(role: str, content: Any) -> None:
            if not content:
                return
            if converted and converted[-1]["role"] == role:
                previous = converted[-1]["content"]
                if isinstance(previous, str) and isinstance(content, str):
                    converted[-1]["content"] = (
                        previous + "\n\n" + content if previous and content else previous or content
                    )
                    return
                converted[-1]["content"] = as_blocks(previous) + as_blocks(content)
                return
            converted.append({"role": role, "content": content})

        for raw in messages:
            if not isinstance(raw, Mapping):
                continue
            role = str(raw.get("role") or "user")
            content = raw.get("content")
            if role == "system":
                if isinstance(content, str) and content:
                    system_parts.append(content)
                continue
            if role == "system_jit":
                if isinstance(content, str) and content:
                    append_message("user", content)
                continue
            if role == "tool":
                tool_call_id = str(raw.get("tool_call_id") or "")
                text = content if isinstance(content, str) else json.dumps(content, ensure_ascii=False, sort_keys=True)
                append_message(
                    "user",
                    [
                        {
                            "type": "tool_result",
                            "tool_use_id": tool_call_id,
                            "content": text,
                        }
                    ],
                )
                continue
            if role == "assistant":
                tool_calls = raw.get("tool_calls")
                if isinstance(tool_calls, list) and tool_calls:
                    blocks: list[dict[str, Any]] = []
                    if isinstance(content, str) and content:
                        blocks.append({"type": "text", "text": content})
                    for call in tool_calls:
                        if not isinstance(call, Mapping):
                            continue
                        function = call.get("function") if isinstance(call.get("function"), Mapping) else {}
                        arguments_raw = function.get("arguments")
                        if isinstance(arguments_raw, str):
                            try:
                                parsed_args = json.loads(arguments_raw)
                            except ValueError:
                                parsed_args = {}
                        elif isinstance(arguments_raw, Mapping):
                            parsed_args = dict(arguments_raw)
                        else:
                            parsed_args = {}
                        if not isinstance(parsed_args, Mapping):
                            parsed_args = {}
                        blocks.append(
                            {
                                "type": "tool_use",
                                "id": str(call.get("id") or f"toolu_{len(blocks)}"),
                                "name": str(function.get("name") or ""),
                                "input": dict(parsed_args),
                            }
                        )
                    append_message("assistant", blocks)
                elif isinstance(content, str) and content:
                    append_message("assistant", content)
                continue
            # user / developer
            if isinstance(content, str):
                append_message("user", content)
            elif isinstance(content, list):
                blocks = []
                for item in content:
                    if isinstance(item, str):
                        blocks.append({"type": "text", "text": item})
                    elif isinstance(item, Mapping) and item.get("type") == "text":
                        blocks.append({"type": "text", "text": str(item.get("text") or "")})
                append_message("user", blocks)
        return "\n\n".join(system_parts), converted

    @staticmethod
    def _anthropic_tools(
        tools: list[dict[str, Any]] | None,
        prompt_caching: bool,
        cache_ttl_value: str | None = None,
    ) -> list[dict[str, Any]] | None:
        if tools is None:
            return None
        converted: list[dict[str, Any]] = []
        for tool in tools:
            if not isinstance(tool, Mapping):
                continue
            function = tool.get("function") if isinstance(tool.get("function"), Mapping) else tool
            name = str(function.get("name") or "").strip()
            if not name:
                continue
            schema_value = function.get("parameters")
            if not isinstance(schema_value, Mapping):
                schema_value = {"type": "object", "properties": {}}
            converted.append(
                {
                    "name": name,
                    "description": str(function.get("description") or ""),
                    "input_schema": dict(schema_value),
                }
            )
        if converted and prompt_caching:
            last = dict(converted[-1])
            cache_control: dict[str, str] = {"type": "ephemeral"}
            if cache_ttl_value:
                cache_control["ttl"] = str(cache_ttl_value)
            last["cache_control"] = cache_control
            converted[-1] = last
        return converted or None

    @staticmethod
    def _anthropic_tool_choice(tool_choice: Any) -> dict[str, Any] | None:
        if tool_choice is None:
            return None
        if isinstance(tool_choice, str):
            normalized = tool_choice.strip().lower()
            if normalized == "auto":
                return {"type": "auto"}
            if normalized == "required":
                return {"type": "any"}
            return None
        if isinstance(tool_choice, Mapping):
            function = tool_choice.get("function")
            if isinstance(function, Mapping) and function.get("name"):
                return {"type": "tool", "name": str(function["name"])}
            if tool_choice.get("type") == "tool" and tool_choice.get("name"):
                return {"type": "tool", "name": str(tool_choice["name"])}
        return None

    def _build_anthropic_body(
        self,
        binding: ModelBinding,
        messages: list[dict[str, Any]],
        *,
        stream: bool,
        max_tokens: int | None,
        temperature: float | None,
        tools: list[dict[str, Any]] | None,
        tool_choice: Any,
        extra_body: Mapping[str, Any] | None,
        reasoning_effort: str | None,
        prompt_caching: bool | None = None,
    ) -> dict[str, Any]:
        system, converted_messages = self._anthropic_messages(messages)
        body: dict[str, Any] = {
            "model": binding.model_id,
            "messages": _scrub_value(converted_messages, self.vault),
            "stream": bool(stream),
        }
        if system:
            body["system"] = self.vault.scrub(system).text
        effective_max_tokens = (
            binding.output_limit if max_tokens is None else max_tokens
        )
        if effective_max_tokens is None or int(effective_max_tokens) <= 0:
            effective_max_tokens = 4096
        body["max_tokens"] = int(effective_max_tokens)
        if temperature is not None:
            body["temperature"] = temperature
        caching_enabled = bool(
            binding.prompt_caching if prompt_caching is None else prompt_caching
        )
        anthropic_ttl = (
            binding.cache_ttl_value
            if binding.cache_ttl_api == "anthropic_ttl"
            else None
        )
        anthropic_tools = self._anthropic_tools(
            tools,
            caching_enabled,
            cache_ttl_value=anthropic_ttl,
        )
        if anthropic_tools is not None:
            body["tools"] = _scrub_value(anthropic_tools, self.vault)
        choice = self._anthropic_tool_choice(tool_choice)
        if choice is not None:
            body["tool_choice"] = choice
        if caching_enabled:
            cache_control: dict[str, str] = {"type": "ephemeral"}
            if anthropic_ttl:
                cache_control["ttl"] = str(anthropic_ttl)
            body["cache_control"] = cache_control
        self._apply_reasoning_fields(body, binding, reasoning_effort)
        if extra_body:
            for key, value in extra_body.items():
                scrubbed = _scrub_value(value, self.vault)
                existing = body.get(key)
                if isinstance(existing, Mapping) and isinstance(scrubbed, Mapping):
                    merged = dict(existing)
                    merged.update(scrubbed)
                    body[key] = merged
                else:
                    body[key] = scrubbed
        return body

    def _build_body(
        self,
        binding: ModelBinding,
        messages: list[dict[str, Any]],
        *,
        stream: bool,
        max_tokens: int | None,
        temperature: float | None,
        tools: list[dict[str, Any]] | None,
        tool_choice: Any,
        extra_body: Mapping[str, Any] | None,
        reasoning_effort: str | None,
    ) -> dict[str, Any]:
        if binding.protocol == "anthropic":
            return self._build_anthropic_body(
                binding,
                messages,
                stream=stream,
                max_tokens=max_tokens,
                temperature=temperature,
                tools=tools,
                tool_choice=tool_choice,
                extra_body=extra_body,
                reasoning_effort=reasoning_effort,
            )
        body: dict[str, Any] = {
            "model": binding.model_id,
            "messages": messages,
            "stream": stream,
        }
        if stream:
            body["stream_options"] = {"include_usage": True}
        effective_max_tokens = (
            binding.output_limit if max_tokens is None else max_tokens
        )
        if effective_max_tokens is not None:
            body["max_tokens"] = int(effective_max_tokens)
        if temperature is not None:
            body["temperature"] = temperature
        if tools is not None:
            body["tools"] = _scrub_value(tools, self.vault)
        if tool_choice is not None:
            body["tool_choice"] = _scrub_value(tool_choice, self.vault)
        if binding.prompt_caching:
            if binding.cache_ttl_api == "openai_retention" and binding.cache_ttl_value:
                body["prompt_cache_retention"] = str(binding.cache_ttl_value)
            elif binding.cache_ttl_api == "openai_options" and binding.cache_ttl_value:
                body["prompt_cache_options"] = {
                    "ttl": str(binding.cache_ttl_value)
                }
        self._apply_reasoning_fields(body, binding, reasoning_effort)
        if extra_body:
            for key, value in extra_body.items():
                scrubbed = _scrub_value(value, self.vault)
                existing = body.get(key)
                if isinstance(existing, Mapping) and isinstance(scrubbed, Mapping):
                    merged = dict(existing)
                    merged.update(scrubbed)
                    body[key] = merged
                else:
                    body[key] = scrubbed
        return body

    async def _post_non_stream(
        self,
        body: dict[str, Any],
        *,
        spec: ProviderSpec | None = None,
        headers: dict[str, str] | None = None,
    ) -> tuple[dict[str, Any], str | None, str | None]:
        provider = spec or resolve_provider(self.config)
        label = self._provider_label(provider)
        url = self._endpoint_url(provider)
        try:
            async with self._http() as client:
                response = await client.post(
                    url,
                    json=body,
                    headers=headers if headers is not None else self._headers(provider),
                    timeout=self.timeout_sec,
                )
        except httpx.HTTPError as exc:
            raise RouterTransportError(
                self._safe_error(f"{label} transport error: {exc}"),
                provider=provider.key,
                legacy=provider.legacy_gateway,
            ) from exc
        if response.status_code >= 400:
            self._raise_http_error(provider, response.status_code, response.text)
        try:
            payload = response.json()
        except ValueError as exc:
            raise RouterError(
                f"{label} returned non-JSON response",
                provider=provider.key,
                legacy=provider.legacy_gateway,
            ) from exc
        if not isinstance(payload, Mapping):
            raise RouterError(
                f"{label} returned an unexpected payload",
                provider=provider.key,
                legacy=provider.legacy_gateway,
            )
        error_message = _extract_payload_error(payload)
        if error_message is not None:
            raise RouterError(
                self._safe_error(f"{label} error payload: {error_message}")[:500],
                terminal=True,
                provider=provider.key,
                legacy=provider.legacy_gateway,
            )
        return dict(payload), response.headers.get("x-request-id"), None

    async def _post_stream(
        self,
        body: dict[str, Any],
        on_delta: Callable[[str], Any] | None = None,
        *,
        spec: ProviderSpec | None = None,
        headers: dict[str, str] | None = None,
    ) -> tuple[str, list[dict[str, Any]] | None, Mapping[str, Any] | None, str | None, str | None, str | None]:
        provider = spec or resolve_provider(self.config)
        label = self._provider_label(provider)
        url = self._endpoint_url(provider)
        request_headers = headers if headers is not None else self._headers(provider)
        content_parts: list[str] = []
        tool_calls: dict[int, dict[str, Any]] = {}
        usage: Mapping[str, Any] | None = None
        model_name: str | None = None
        finish_reason: str | None = None
        response_id: str | None = None

        async def emit(piece: str) -> None:
            if on_delta is None:
                return
            outcome = on_delta(piece)
            if inspect.isawaitable(outcome):
                await outcome

        data_lines: list[str] = []
        anthropic_event = False

        async def handle_event_payload() -> bool:
            nonlocal response_id, model_name, usage, finish_reason, anthropic_event
            if not data_lines:
                return False
            payload = "\n".join(data_lines)
            data_lines.clear()
            chunk = self._parse_sse_payload(payload)
            if chunk is None:
                return False
            if provider.protocol == "anthropic":
                event_type = str(chunk.get("type") or "")
                if event_type == "message_start":
                    message = chunk.get("message")
                    if isinstance(message, Mapping):
                        if message.get("id") and response_id is None:
                            response_id = str(message["id"])
                        if message.get("model"):
                            model_name = str(message["model"])
                        if isinstance(message.get("usage"), Mapping):
                            usage = dict(message["usage"])
                elif event_type == "content_block_start":
                    block = chunk.get("content_block")
                    index = _as_int(chunk.get("index")) or 0
                    if isinstance(block, Mapping):
                        if block.get("type") == "tool_use":
                            tool_calls[index] = {
                                "id": block.get("id"),
                                "type": "function",
                                "function": {
                                    "name": str(block.get("name") or ""),
                                    "arguments": "",
                                },
                            }
                        elif block.get("type") == "text" and block.get("text"):
                            piece = str(block["text"])
                            content_parts.append(piece)
                            await emit(piece)
                elif event_type == "content_block_delta":
                    delta = chunk.get("delta")
                    if isinstance(delta, Mapping):
                        delta_type = str(delta.get("type") or "")
                        if delta_type == "text_delta" and isinstance(delta.get("text"), str):
                            piece = str(delta["text"])
                            content_parts.append(piece)
                            if piece:
                                await emit(piece)
                        elif delta_type == "input_json_delta":
                            index = _as_int(chunk.get("index")) or 0
                            entry = tool_calls.setdefault(
                                index,
                                {
                                    "id": f"toolu_{index}",
                                    "type": "function",
                                    "function": {"name": "", "arguments": ""},
                                },
                            )
                            entry["function"]["arguments"] += str(delta.get("partial_json") or "")
                elif event_type == "message_delta":
                    delta = chunk.get("delta")
                    if isinstance(delta, Mapping) and delta.get("stop_reason") is not None:
                        finish_reason = str(delta["stop_reason"])
                    if isinstance(chunk.get("usage"), Mapping):
                        merged = dict(usage or {})
                        merged.update(chunk["usage"])
                        usage = merged
                elif event_type == "message_stop":
                    return True
                elif event_type == "error":
                    error_value = chunk.get("error")
                    if isinstance(error_value, Mapping):
                        message = error_value.get("message") or json.dumps(
                            dict(error_value), ensure_ascii=False, sort_keys=True
                        )
                    else:
                        message = error_value
                    raise RouterError(
                        self._safe_error(f"{label} stream error: {message}")[:500],
                        terminal=True,
                        provider=provider.key,
                        legacy=provider.legacy_gateway,
                    )
                return False
            error_value = _extract_payload_error(chunk)
            if error_value is not None:
                raise RouterError(
                    self._safe_error(
                        f"{label} stream error: {error_value}"
                    )[:500],
                    terminal=True,
                    provider=provider.key,
                    legacy=provider.legacy_gateway,
                )
            if chunk.get("_done"):
                return True
            if chunk.get("id") and response_id is None:
                response_id = str(chunk["id"])
            if chunk.get("model"):
                model_name = str(chunk["model"])
            if isinstance(chunk.get("usage"), Mapping):
                usage = chunk["usage"]
            choices = chunk.get("choices")
            if not isinstance(choices, list) or not choices:
                return False
            choice = choices[0] if isinstance(choices[0], Mapping) else {}
            if choice.get("finish_reason") is not None:
                finish_reason = str(choice["finish_reason"])
            delta = choice.get("delta")
            if not isinstance(delta, Mapping):
                return False
            piece = delta.get("content")
            if isinstance(piece, str):
                content_parts.append(piece)
                if piece:
                    await emit(piece)
            self._accumulate_tool_calls(tool_calls, delta.get("tool_calls"))
            return False

        try:
            async with self._http() as client:
                async with client.stream(
                    "POST", url, json=body, headers=request_headers, timeout=self.timeout_sec
                ) as response:
                    if response.status_code >= 400:
                        raw = await response.aread()
                        self._raise_http_error(
                            provider,
                            response.status_code,
                            raw.decode("utf-8", "replace"),
                        )
                    content_type = str(
                        response.headers.get("content-type", "")
                    ).lower()
                    if "text/event-stream" not in content_type:
                        # Some gateways/mocks ignore stream=true and answer with
                        # a normal JSON completion.  Parse it as one big delta so
                        # callers still receive content, tool calls and usage.
                        raw = await response.aread()
                        try:
                            payload = __import__("json").loads(raw.decode("utf-8"))
                        except (UnicodeDecodeError, ValueError) as exc:
                            raise RouterError(
                                f"{label} returned non-JSON response",
                                provider=provider.key,
                                legacy=provider.legacy_gateway,
                            ) from exc
                        if not isinstance(payload, Mapping):
                            raise RouterError(
                                f"{label} returned an unexpected payload",
                                provider=provider.key,
                                legacy=provider.legacy_gateway,
                            )
                        error_message = _extract_payload_error(payload)
                        if error_message is not None:
                            raise RouterError(
                                self._safe_error(
                                    f"{label} stream error: {error_message}"
                                )[:500],
                                terminal=True,
                                provider=provider.key,
                                legacy=provider.legacy_gateway,
                            )
                        if provider.protocol == "anthropic":
                            response_id = str(payload["id"]) if payload.get("id") else None
                            if payload.get("model"):
                                model_name = str(payload["model"])
                            if isinstance(payload.get("usage"), Mapping):
                                usage = payload["usage"]
                            if payload.get("stop_reason") is not None:
                                finish_reason = str(payload["stop_reason"])
                            blocks = payload.get("content")
                            if isinstance(blocks, list):
                                for block in blocks:
                                    if not isinstance(block, Mapping):
                                        continue
                                    if block.get("type") == "text":
                                        piece = str(block.get("text") or "")
                                        if piece:
                                            content_parts.append(piece)
                                            await emit(piece)
                                    elif block.get("type") == "tool_use":
                                        tool_calls[len(tool_calls)] = {
                                            "id": block.get("id"),
                                            "type": "function",
                                            "function": {
                                                "name": str(block.get("name") or ""),
                                                "arguments": json.dumps(
                                                    block.get("input") or {},
                                                    ensure_ascii=False,
                                                    sort_keys=True,
                                                ),
                                            },
                                        }
                            return (
                                "".join(content_parts),
                                [tool_calls[index] for index in sorted(tool_calls)] or None,
                                usage,
                                finish_reason,
                                model_name,
                                response_id,
                            )
                        response_id = (
                            str(payload["id"]) if payload.get("id") else None
                        )
                        if payload.get("model"):
                            model_name = str(payload["model"])
                        if isinstance(payload.get("usage"), Mapping):
                            usage = payload["usage"]
                        choices = payload.get("choices")
                        choice = (
                            choices[0]
                            if isinstance(choices, list)
                            and choices
                            and isinstance(choices[0], Mapping)
                            else {}
                        )
                        if choice.get("finish_reason") is not None:
                            finish_reason = str(choice["finish_reason"])
                        message = (
                            choice.get("message")
                            if isinstance(choice.get("message"), Mapping)
                            else {}
                        )
                        content_value = message.get("content")
                        if isinstance(content_value, str):
                            content_parts.append(content_value)
                            if content_value:
                                await emit(content_value)
                        normalized_tools = _normalize_tool_calls(
                            message.get("tool_calls")
                        )
                        return (
                            "".join(content_parts),
                            normalized_tools,
                            usage,
                            finish_reason,
                            model_name,
                            response_id,
                        )
                    async for raw_line in response.aiter_lines():
                        line = raw_line.rstrip("\r")
                        if line == "":
                            if await handle_event_payload():
                                break
                            continue
                        if line.startswith(":"):
                            continue
                        if line.startswith("event:"):
                            if provider.protocol == "anthropic":
                                anthropic_event = True
                            continue
                        if line.startswith("data:"):
                            value = line[5:]
                            if value.startswith(" "):
                                value = value[1:]
                            data_lines.append(value)
                    if data_lines:
                        await handle_event_payload()
        except RouterError:
            raise
        except httpx.HTTPError as exc:
            raise RouterTransportError(
                self._safe_error(f"{label} transport error: {exc}"),
                provider=provider.key,
                legacy=provider.legacy_gateway,
            ) from exc
        normalized_tools = [
            tool_calls[index] for index in sorted(tool_calls)
        ] or None
        return (
            "".join(content_parts),
            normalized_tools,
            usage,
            finish_reason,
            model_name,
            response_id,
        )

    def _parse_sse_payload(self, payload: str) -> dict[str, Any] | None:
        data = payload.strip()
        if not data:
            return None
        if data == "[DONE]":
            return {"_done": True}
        try:
            parsed = json.loads(data)
        except ValueError as exc:
            raise RouterError(
                self._safe_error(
                    f"9Router returned malformed SSE JSON: {data[:200]}"
                )
            ) from exc
        if not isinstance(parsed, dict):
            raise RouterError(
                self._safe_error(
                    f"9Router returned an unexpected SSE payload: {data[:200]}"
                )
            )
        return parsed

    def _parse_sse_line(self, line: str) -> dict[str, Any] | None:
        stripped = line.strip()
        if not stripped or stripped.startswith(":") or not stripped.startswith("data:"):
            return None
        return self._parse_sse_payload(stripped[5:])

    @staticmethod
    def _accumulate_tool_calls(
        accumulator: dict[int, dict[str, Any]], raw_calls: Any
    ) -> None:
        if not isinstance(raw_calls, list):
            return
        for position, raw in enumerate(raw_calls):
            if not isinstance(raw, Mapping):
                continue
            index = _as_int(raw.get("index"))
            if index is None:
                index = position
            entry = accumulator.setdefault(
                index,
                {
                    "id": raw.get("id"),
                    "type": raw.get("type", "function"),
                    "function": {"name": "", "arguments": ""},
                },
            )
            if raw.get("id"):
                entry["id"] = raw["id"]
            if raw.get("type"):
                entry["type"] = raw["type"]
            function = raw.get("function")
            if isinstance(function, Mapping):
                if function.get("name"):
                    entry["function"]["name"] += str(function["name"])
                if function.get("arguments"):
                    entry["function"]["arguments"] += str(function["arguments"])

    @staticmethod
    def _error_reason(exc: RouterError) -> str:
        if isinstance(exc, RouterHTTPError):
            return f"HTTP {exc.status_code}"
        return type(exc).__name__

    def _safe_error(self, message: str) -> str:
        text = str(message)
        raw_key = os.environ.get(API_KEY_ENV)
        keys: set[str] = set(self._known_keys)
        if raw_key:
            keys.add(raw_key)
            keys.add(raw_key.strip())
        for key in sorted((item for item in keys if item), key=len, reverse=True):
            text = text.replace(key, "[REDACTED]")
        return self.vault.scrub(text).text

    # --- Telemetry --------------------------------------------------------

    def _ensure_usage_db(self) -> None:
        assert self.usage_db_path is not None
        if not self._usage_db_initialized:
            db.init_global_usage_db(self.usage_db_path)
            self._usage_db_initialized = True

    @staticmethod
    def _scrub_optional_text(
        value: str | ScrubbedText | None, vault: LocalTokenVault
    ) -> ScrubbedText | None:
        if value is None:
            return None
        if isinstance(value, ScrubbedText):
            return value
        return vault.scrub(str(value))

    def _record(
        self,
        *,
        request_id: str,
        binding: ModelBinding,
        usage: UsageMetrics,
        latency_ms: int,
        session_id: str,
        project_hash: str,
        execution_mode: str,
        task_id: str | ScrubbedText | None,
        run_id: str | ScrubbedText | None,
        scenario: str | ScrubbedText | None,
        variant: str | ScrubbedText | None,
        lane: str | None,
        epoch_number: int | None,
        flush_reason: str | None,
        tier0_saved_tokens_est: int,
        esgl_saved_tokens_est: int,
        rehydration_count: int = 0,
        attempts: int = 1,
        failed_attempts: list[dict[str, Any]] | None = None,
    ) -> None:
        if self.usage_db_path is None:
            return
        self._ensure_usage_db()
        conn = db.connect(self.usage_db_path)

        def scrub_plain(value: Any) -> str | None:
            if value is None:
                return None
            return self.vault.scrub(str(value)).text

        request_id = str(scrub_plain(request_id))
        project_hash = str(scrub_plain(project_hash))
        session_id = str(scrub_plain(session_id))
        execution_mode = str(scrub_plain(execution_mode))
        gateway_version = scrub_plain(usage.gateway_version)
        lane_value = scrub_plain(lane)
        flush_reason_value = scrub_plain(flush_reason)
        try:
            exists = conn.execute(
                "SELECT 1 FROM llm_usage_events WHERE source = ? AND request_id = ?",
                ("delta_harness", request_id),
            ).fetchone()
            if exists is not None:
                return
            failed_attempts_json = self.vault.scrub(
                json.dumps(
                    list(failed_attempts or []),
                    ensure_ascii=False,
                    sort_keys=True,
                )
            )
            db.insert_usage_event(
                conn,
                request_id=request_id,
                project_hash=project_hash,
                session_id=session_id,
                execution_mode=execution_mode,
                agent_tier=str(scrub_plain(binding.agent_tier)),
                provider=str(scrub_plain(binding.provider)),
                model_id=str(scrub_plain(binding.model_id)),
                source="delta_harness",
                raw_input_tokens=usage.raw_input_tokens,
                gateway_buffer_applied=usage.gateway_buffer_applied,
                gateway_version=gateway_version,
                input_tokens=usage.input_tokens,
                cached_tokens=usage.cached_tokens,
                cache_write_tokens=usage.cache_write_tokens,
                reasoning_tokens=usage.reasoning_tokens,
                output_tokens=usage.output_tokens,
                tier0_saved_tokens_est=int(tier0_saved_tokens_est or 0),
                esgl_saved_tokens_est=int(esgl_saved_tokens_est or 0),
                rehydration_count=int(rehydration_count or 0),
                attempts=attempts,
                failed_attempts_json=failed_attempts_json,
                cost_usd_est=None,
                usage_status=usage.usage_status,
                latency_ms=latency_ms,
                task_id=self._scrub_optional_text(task_id, self.vault),
                run_id=self._scrub_optional_text(run_id, self.vault),
                scenario=self._scrub_optional_text(scenario, self.vault),
                variant=self._scrub_optional_text(variant, self.vault),
                lane=lane_value,
                epoch_number=epoch_number,
                flush_reason=flush_reason_value,
                vault=self.vault,
            )
            conn.commit()
        finally:
            conn.close()

    # --- Chat -------------------------------------------------------------

    async def chat(
        self,
        messages: list[dict[str, Any]],
        *,
        role: str = "executor",
        model: str | None = None,
        stream: bool = False,
        on_delta: Callable[[str], Any] | None = None,
        request_id: str | None = None,
        max_tokens: int | None = None,
        temperature: float | None = None,
        tools: list[dict[str, Any]] | None = None,
        tool_choice: Any = None,
        reasoning_effort: str | None = None,
        extra_body: Mapping[str, Any] | None = None,
        allow_fallback: bool = True,
        session_id: str | None = None,
        project_hash: str | None = None,
        execution_mode: str | None = None,
        task_id: str | ScrubbedText | None = None,
        run_id: str | ScrubbedText | None = None,
        scenario: str | ScrubbedText | None = None,
        variant: str | ScrubbedText | None = None,
        lane: str | None = None,
        epoch_number: int | None = None,
        flush_reason: str | None = None,
        tier0_saved_tokens_est: int = 0,
        esgl_saved_tokens_est: int = 0,
        rehydration_count: int = 0,
        on_attempt_event: Callable[[RouterAttemptEvent], Any] | None = None,
    ) -> ChatResult:
        """Send one logical chat request; always records one usage row."""
        if on_delta is not None:
            stream = True
        request_id = request_id or f"req-{uuid.uuid4().hex}"
        session_id = session_id or self.session_id
        project_hash = project_hash or self.project_hash
        execution_mode = execution_mode or self.execution_mode
        if execution_mode not in ("coding", "workflow", "multi-agent"):
            execution_mode = "coding"

        started = time.perf_counter()
        deadline = (
            time.monotonic() + self.request_timeout_sec
            if self.request_timeout_sec is not None
            else None
        )
        attempts = 0
        last_error: RouterError | None = None
        fallback_used = False
        timed_out = False
        suppress_streaming = False
        terminal_recorded = False
        terminal_error = False
        failed_attempts: list[dict[str, Any]] = []
        synthetic_model = str(model or "unknown")
        last_binding = ModelBinding(
            role=str(role or "executor"),
            agent_tier=str(role or "unknown"),
            model_id=synthetic_model,
            provider=_provider_for(synthetic_model),
        )

        def timeout_exc() -> RouterTimeoutError:
            return RouterTimeoutError(
                self._safe_error(
                    "9Router total request timeout after "
                    f"{self.request_timeout_sec:g}s"
                )
            )

        def deadline_expired() -> bool:
            return deadline is not None and time.monotonic() >= deadline

        event_handler = (
            on_attempt_event
            if on_attempt_event is not None
            else self.on_attempt_event
        )

        async def emit_attempt_event(event: RouterAttemptEvent) -> None:
            if event_handler is None:
                return
            outcome = event_handler(event)
            if inspect.isawaitable(outcome):
                await outcome

        try:
            binding = resolve_model_binding(
                self.config, role, model_override=model
            )
            last_binding = binding
            candidates: list[tuple[ModelBinding, bool]] = [(binding, False)]
            if allow_fallback and binding.fallback_model and role.lower() not in (
                "fallback",
                "worker_free",
            ):
                try:
                    fallback_binding = resolve_fallback_binding(
                        self.config, binding
                    )
                except ValueError:
                    fallback_binding = None
                if (
                    fallback_binding is not None
                    and fallback_binding.model_id != binding.model_id
                ):
                    candidates.append((fallback_binding, True))

            scrubbed_messages = _scrub_messages(messages, self.vault)

            for candidate_index, (candidate, is_fallback) in enumerate(candidates):
                for retry in range(self.max_retries + 1):
                    if deadline_expired():
                        last_error = timeout_exc()
                        timed_out = True
                        break
                    last_binding = candidate
                    attempts += 1
                    attempt_delta_emitted = False
                    attempt_callback_failed = False

                    async def attempt_on_delta(piece: str) -> None:
                        nonlocal attempt_delta_emitted, attempt_callback_failed
                        if suppress_streaming:
                            return None
                        attempt_delta_emitted = True
                        if on_delta is None:
                            return None
                        try:
                            outcome = on_delta(piece)
                            if inspect.isawaitable(outcome):
                                await outcome
                        except BaseException:
                            attempt_callback_failed = True
                            raise
                        return None

                    try:
                        attempt_coro = self._attempt(
                            candidate,
                            scrubbed_messages,
                            stream=stream,
                            on_delta=(
                                attempt_on_delta
                                if on_delta is not None
                                else None
                            ),
                            request_id=request_id,
                            max_tokens=max_tokens,
                            temperature=temperature,
                            tools=tools,
                            tool_choice=tool_choice,
                            reasoning_effort=reasoning_effort,
                            extra_body=extra_body,
                        )
                        if deadline is None:
                            result = await attempt_coro
                        else:
                            remaining = deadline - time.monotonic()
                            if remaining <= 0:
                                attempt_coro.close()
                                raise timeout_exc()
                            try:
                                result = await asyncio.wait_for(
                                    attempt_coro, timeout=remaining
                                )
                            except TimeoutError as exc:
                                raise timeout_exc() from exc
                    except RouterError as exc:
                        if attempt_callback_failed:
                            failed_attempts.append(
                                {
                                    "attempt": attempts,
                                    "model": candidate.model_id,
                                    "reason": type(exc).__name__,
                                }
                            )
                            raise
                        if attempt_delta_emitted:
                            suppress_streaming = True
                        last_error = exc
                        reason = self._error_reason(exc)
                        terminal = bool(getattr(exc, "terminal", False)) or (
                            isinstance(exc, RouterHTTPError)
                            and exc.status_code == 401
                        )
                        if terminal:
                            retryable = False
                        elif isinstance(exc, RouterTimeoutError):
                            retryable = False
                            timed_out = True
                        elif isinstance(exc, RouterHTTPError):
                            retryable = exc.status_code in _RETRYABLE_STATUS
                        elif isinstance(exc, RouterTransportError):
                            retryable = True
                        else:
                            retryable = False
                        if deadline_expired():
                            retryable = False
                        has_next_candidate = candidate_index < len(candidates) - 1
                        next_action: str | None = None
                        if retryable and retry < self.max_retries:
                            next_action = "retry"
                        elif (
                            has_next_candidate
                            and not terminal
                            and not deadline_expired()
                            and not isinstance(exc, RouterTimeoutError)
                        ):
                            next_action = "fallback"
                        if terminal:
                            terminal_error = True
                        failed_attempts.append(
                            {
                                "attempt": attempts,
                                "model": candidate.model_id,
                                "reason": reason,
                            }
                        )
                        if next_action == "retry":
                            delay = (
                                min(
                                    _RETRY_BACKOFF_CAP_SEC,
                                    self.retry_backoff_sec * (2 ** retry),
                                )
                                if self.retry_backoff_sec
                                else 0.0
                            )
                            if delay > 0:
                                if deadline is not None:
                                    remaining = deadline - time.monotonic()
                                    if remaining <= 0:
                                        last_error = timeout_exc()
                                        timed_out = True
                                        break
                                    delay = min(delay, remaining)
                                await asyncio.sleep(delay)
                                if deadline_expired():
                                    last_error = timeout_exc()
                                    timed_out = True
                                    break
                            await emit_attempt_event(
                                RouterAttemptEvent(
                                    kind="retry",
                                    attempt=attempts + 1,
                                    model_id=candidate.model_id,
                                    reason=reason,
                                    failed_attempt=attempts,
                                    failed_model_id=candidate.model_id,
                                )
                            )
                            continue
                        if next_action == "fallback":
                            next_candidate = candidates[candidate_index + 1][0]
                            await emit_attempt_event(
                                RouterAttemptEvent(
                                    kind="fallback",
                                    attempt=attempts + 1,
                                    model_id=next_candidate.model_id,
                                    reason=reason,
                                    failed_attempt=attempts,
                                    failed_model_id=candidate.model_id,
                                )
                            )
                        break
                    except Exception as exc:
                        failed_attempts.append(
                            {
                                "attempt": attempts,
                                "model": candidate.model_id,
                                "reason": type(exc).__name__,
                            }
                        )
                        raise
                    latency_ms = max(
                        0, int(round((time.perf_counter() - started) * 1000))
                    )
                    fallback_used = is_fallback
                    result.latency_ms = latency_ms
                    result.attempts = attempts
                    result.fallback_used = fallback_used
                    self._record(
                        request_id=request_id,
                        binding=candidate,
                        usage=result.usage,
                        latency_ms=latency_ms,
                        session_id=session_id,
                        project_hash=project_hash,
                        execution_mode=execution_mode,
                        task_id=task_id,
                        run_id=run_id,
                        scenario=scenario,
                        variant=variant,
                        lane=lane,
                        epoch_number=epoch_number,
                        flush_reason=flush_reason,
                        tier0_saved_tokens_est=tier0_saved_tokens_est,
                        esgl_saved_tokens_est=esgl_saved_tokens_est,
                        rehydration_count=rehydration_count,
                        attempts=attempts,
                        failed_attempts=failed_attempts,
                    )
                    terminal_recorded = True
                    return result
                if terminal_error:
                    break
                if timed_out:
                    break
                if candidate_index == len(candidates) - 1:
                    break

            latency_ms = max(
                0, int(round((time.perf_counter() - started) * 1000))
            )
            self._record(
                request_id=request_id,
                binding=last_binding,
                usage=UsageMetrics(usage_status="failed", cost_usd_est=None),
                latency_ms=latency_ms,
                session_id=session_id,
                project_hash=project_hash,
                execution_mode=execution_mode,
                task_id=task_id,
                run_id=run_id,
                scenario=scenario,
                variant=variant,
                lane=lane,
                epoch_number=epoch_number,
                flush_reason=flush_reason,
                tier0_saved_tokens_est=tier0_saved_tokens_est,
                esgl_saved_tokens_est=esgl_saved_tokens_est,
                rehydration_count=rehydration_count,
                attempts=attempts,
                failed_attempts=failed_attempts,
            )
            terminal_recorded = True
            if last_error is not None:
                raise last_error
            raise RouterError("9Router request failed without an error")
        except BaseException:
            if not terminal_recorded:
                try:
                    latency_ms = max(
                        0, int(round((time.perf_counter() - started) * 1000))
                    )
                    self._record(
                        request_id=request_id,
                        binding=last_binding,
                        usage=UsageMetrics(
                            usage_status="failed", cost_usd_est=None
                        ),
                        latency_ms=latency_ms,
                        session_id=session_id,
                        project_hash=project_hash,
                        execution_mode=execution_mode,
                        task_id=task_id,
                        run_id=run_id,
                        scenario=scenario,
                        variant=variant,
                        lane=lane,
                        epoch_number=epoch_number,
                        flush_reason=flush_reason,
                        tier0_saved_tokens_est=tier0_saved_tokens_est,
                        esgl_saved_tokens_est=esgl_saved_tokens_est,
                        rehydration_count=rehydration_count,
                        attempts=attempts,
                        failed_attempts=failed_attempts,
                    )
                except Exception:
                    pass
            raise

    async def _attempt(
        self,
        binding: ModelBinding,
        messages: list[dict[str, Any]],
        *,
        stream: bool,
        on_delta: Callable[[str], Any] | None = None,
        request_id: str,
        max_tokens: int | None,
        temperature: float | None,
        tools: list[dict[str, Any]] | None,
        tool_choice: Any,
        reasoning_effort: str | None,
        extra_body: Mapping[str, Any] | None,
    ) -> ChatResult:
        spec = self._spec_for_binding(binding)
        key = self._resolve_api_key_for_spec(spec)
        if key:
            from urllib.parse import urlparse

            parsed_base = urlparse(spec.base_url)
            if (
                parsed_base.scheme.lower() == "http"
                and not _is_local_host(spec.host)
            ):
                raise self._provider_key_error(
                    spec,
                    f"Provider {spec.key} menolak base_url http:// non-lokal "
                    f"untuk request ber-API key ({spec.host}); gunakan https "
                    "atau localhost.",
                    remediation=not spec.legacy_gateway,
                )
        if not self._allow_insecure_host_keys and api_key_ref_kind(spec.api_key_ref) in {
            "env",
            "auth",
        }:
            try:
                ensure_host_approval(
                    workspace=self.workspace,
                    provider_key=spec.key,
                    host=spec.host,
                    api_key_ref=spec.api_key_ref,
                    official_hosts=spec.official_hosts,
                    interactive=self.interactive,
                    confirm_fn=self.confirm_fn,
                    base_url=spec.base_url,
                )
            except Exception as exc:
                message = self._safe_error(str(exc))
                hint = (
                    _connect_remediation(spec.key)
                    if not spec.legacy_gateway
                    else None
                )
                if hint and hint not in message:
                    message = f"{message} {hint}"
                raise RouterError(
                    message,
                    terminal=True,
                    provider=spec.key,
                    legacy=spec.legacy_gateway,
                    remediation=hint,
                ) from exc
        headers = self._headers(spec, key)
        body = self._build_body(
            binding,
            messages,
            stream=stream,
            max_tokens=max_tokens,
            temperature=temperature,
            tools=tools,
            tool_choice=tool_choice,
            extra_body=extra_body,
            reasoning_effort=reasoning_effort,
        )
        request_started_at = time.time()
        if stream:
            (
                content,
                tool_calls,
                raw_usage,
                finish_reason,
                model_name,
                response_id,
            ) = await self._post_stream(
                body, on_delta, spec=spec, headers=headers
            )
        else:
            payload, response_id, _ = await self._post_non_stream(
                body, spec=spec, headers=headers
            )
            model_name = str(payload.get("model") or binding.model_id)
            if payload.get("id"):
                response_id = str(payload["id"])
            if spec.protocol == "anthropic":
                blocks = payload.get("content")
                text_parts: list[str] = []
                normalized_tools: list[dict[str, Any]] = []
                if isinstance(blocks, list):
                    for block in blocks:
                        if not isinstance(block, Mapping):
                            continue
                        if block.get("type") == "text":
                            text_parts.append(str(block.get("text") or ""))
                        elif block.get("type") == "tool_use":
                            normalized_tools.append(
                                {
                                    "id": block.get("id"),
                                    "type": "function",
                                    "function": {
                                        "name": str(block.get("name") or ""),
                                        "arguments": json.dumps(
                                            block.get("input") or {},
                                            ensure_ascii=False,
                                            sort_keys=True,
                                        ),
                                    },
                                }
                            )
                content = "".join(text_parts)
                tool_calls = normalized_tools or None
                if payload.get("stop_reason") is not None:
                    finish_reason = str(payload["stop_reason"])
                else:
                    finish_reason = None
            else:
                choices = payload.get("choices")
                choice = (
                    choices[0]
                    if isinstance(choices, list) and choices and isinstance(choices[0], Mapping)
                    else {}
                )
                message = choice.get("message") if isinstance(choice.get("message"), Mapping) else {}
                content_value = message.get("content")
                content = content_value if isinstance(content_value, str) else ""
                tool_calls = _normalize_tool_calls(message.get("tool_calls"))
                finish_reason = (
                    str(choice["finish_reason"])
                    if choice.get("finish_reason") is not None
                    else None
                )
            raw_usage = payload.get("usage") if isinstance(payload.get("usage"), Mapping) else None

        usage = normalize_usage(
            raw_usage,
            buffer_tokens=self._buffer_for_binding(binding),
            gateway_version=self._gateway_version_for_binding(binding),
            protocol=spec.protocol,
        )
        usage = cache_ttl.apply_usage_cache_ttl(
            usage,
            protocol=spec.protocol,
            prompt_caching=binding.prompt_caching,
            ttl_seconds=binding.cache_ttl_seconds,
            ttl_label=binding.cache_ttl_label,
            ttl_api=binding.cache_ttl_api,
            request_started_at=request_started_at,
        )
        provider_name = (
            _provider_for(str(model_name or binding.model_id))
            if spec.legacy_gateway
            else spec.key
        )
        return ChatResult(
            request_id=request_id,
            content=content,
            model_id=str(model_name or binding.model_id),
            provider=provider_name,
            agent_tier=binding.agent_tier,
            usage=usage,
            tool_calls=tool_calls,
            finish_reason=finish_reason,
            extra={"response_id": response_id} if response_id else {},
        )
