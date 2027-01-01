"""Prompt-cache TTL policy, API fields, and countdown tests (v0.5)."""

from __future__ import annotations

import asyncio
import json
import re
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import httpx
import pytest

from delta_harness import cache_ttl
from delta_harness.cli import MeterState
from delta_harness.compiler.vault import LocalTokenVault
from delta_harness.config import ConfigError, load_config
from delta_harness.guard import BudgetGuard
from delta_harness.providers import resolve_provider
from delta_harness.router import NineRouterClient, UsageMetrics
from delta_harness.tui import events as ev
from delta_harness.tui import render
from delta_harness.tui.state import CockpitState, reduce_event

CONFIG_PATH = Path(__file__).resolve().parent / "fixtures" / "harness.config.json"


def _vault() -> LocalTokenVault:
    return LocalTokenVault(
        include_repo_git_shas=False, include_lockfile_hashes=False
    )


def _config(provider: str, **provider_overrides: Any) -> dict[str, Any]:
    if provider == "anthropic":
        entry: dict[str, Any] = {
            "preset": "anthropic",
            "type": "anthropic",
            "base_url": "https://api.anthropic.com",
            "api_key": "{env:ANTHROPIC_API_KEY}",
        }
        model_id = "claude-main"
        env_key = "ANTHROPIC_API_KEY"
        env_value = "anthropic-cache-test-key-123456"
    else:
        entry = {
            "preset": provider,
            "type": "openai-compatible",
            "base_url": (
                "https://api.openai.com/v1"
                if provider == "openai"
                else "https://api.deepseek.com"
                if provider == "deepseek"
                else "http://localhost:20128/v1"
            ),
            "api_key": "{env:OPENAI_API_KEY}",
        }
        model_id = "cache-test-model"
        env_key = "OPENAI_API_KEY"
        env_value = "openai-cache-test-key-123456"
    entry.update(provider_overrides)
    return {
        "providers": {provider: entry},
        "models": {
            "default_single_lane_role": "executor",
            "planner": {
                "provider": provider,
                "id": model_id,
                "context_limit": 100_000,
                "output_limit": 8_000,
            },
            "executor": {
                "provider": provider,
                "id": model_id,
                "context_limit": 100_000,
                "output_limit": 8_000,
            },
        },
        "_env": {env_key: env_value},
    }


def _apply_env(monkeypatch: pytest.MonkeyPatch, cfg: dict[str, Any]) -> dict[str, Any]:
    env = cfg.pop("_env", {})
    for key, value in env.items():
        monkeypatch.setenv(key, value)
    return cfg


def _anthropic_response(usage: dict[str, Any]) -> httpx.Response:
    return httpx.Response(
        200,
        json={
            "id": "msg_cache",
            "type": "message",
            "role": "assistant",
            "model": "claude-main",
            "content": [{"type": "text", "text": "ok"}],
            "stop_reason": "end_turn",
            "usage": usage,
        },
    )


def _openai_response(usage: dict[str, Any]) -> httpx.Response:
    return httpx.Response(
        200,
        json={
            "id": "chatcmpl-cache",
            "model": "cache-test-model",
            "choices": [
                {
                    "message": {"role": "assistant", "content": "ok"},
                    "finish_reason": "stop",
                }
            ],
            "usage": usage,
        },
    )


def test_cache_ttl_policy_maps_anthropic_and_openai_sdk_fields() -> None:
    anthropic_default = cache_ttl.resolve_cache_ttl_policy("anthropic")
    assert anthropic_default.seconds == 300
    assert anthropic_default.label == "5m"
    assert anthropic_default.api == "anthropic_ttl"
    assert anthropic_default.wire_value == "5m"

    anthropic_long = cache_ttl.resolve_cache_ttl_policy(
        "anthropic", configured="1h"
    )
    assert anthropic_long.seconds == 3600
    assert anthropic_long.wire_value == "1h"
    # Numeric aliases matching a supported SDK TTL are normalized.
    assert cache_ttl.normalize_anthropic_ttl(300) == (300, "5m")
    assert cache_ttl.normalize_anthropic_ttl("3600s") == (3600, "1h")
    with pytest.raises(ValueError, match="5m.*1h"):
        cache_ttl.resolve_cache_ttl_policy("anthropic", configured="30m")

    retention = cache_ttl.resolve_cache_ttl_policy(
        "openai-compatible", preset="openai", configured="24h"
    )
    assert retention.seconds == 86_400
    assert retention.api == "openai_retention"
    assert retention.wire_value == "24h"

    in_memory = cache_ttl.resolve_cache_ttl_policy(
        "openai-compatible", preset="openai", configured="in_memory"
    )
    assert in_memory.seconds == 300
    assert in_memory.api == "openai_retention"
    assert in_memory.wire_value == "in_memory"

    options = cache_ttl.resolve_cache_ttl_policy(
        "openai-compatible", preset="openai", configured="30m"
    )
    assert options.seconds == 1800
    assert options.api == "openai_options"
    assert options.wire_value == "30m"

    custom = cache_ttl.resolve_cache_ttl_policy(
        "openai-compatible", preset="9router", configured="2m"
    )
    assert custom.seconds == 120
    assert custom.api == "client_assumed"
    assert custom.wire_value is None

    deepseek_default = cache_ttl.resolve_cache_ttl_policy(
        "openai-compatible", preset="deepseek"
    )
    assert deepseek_default.seconds == 65
    assert deepseek_default.label == "65s"

    for bad in ("0s", "-5m", "", "garbage", True):
        with pytest.raises(ValueError):
            cache_ttl.resolve_cache_ttl_policy(
                "openai-compatible", configured=bad
            )


def test_countdown_formats_until_expiry_as_cache_miss() -> None:
    assert cache_ttl.format_countdown(300) == "05:00"
    assert cache_ttl.format_countdown(3600) == "01:00:00"
    assert cache_ttl.format_countdown(0) == "00:00"
    assert cache_ttl.format_countdown(-2) == "00:00"
    assert cache_ttl.format_countdown(59.2) == "01:00"

    active = cache_ttl.format_cache_ttl_detail(
        status="hit",
        ttl_seconds=300,
        expires_at=400.0,
        label="5m",
        api="anthropic_ttl",
        now=100.0,
    )
    assert active == "Cache TTL: 05:00 tersisa (5m, anthropic)"
    assert (
        cache_ttl.format_cache_ttl_detail(
            status="written",
            ttl_seconds=300,
            expires_at=400.0,
            label="5m",
            api="openai_retention",
            now=250.0,
        )
        == "Cache TTL: 02:30 tersisa (5m, openai)"
    )
    expired = cache_ttl.format_cache_ttl_detail(
        status="hit",
        ttl_seconds=300,
        expires_at=400.0,
        label="5m",
        api="anthropic_ttl",
        now=400.0,
    )
    assert "00:00" in expired
    assert "habis" in expired
    assert "cache miss" in expired
    assert cache_ttl.format_cache_ttl_detail(
        status="miss",
        ttl_seconds=300,
        expires_at=None,
        label="5m",
        api="anthropic_ttl",
    ) == "Cache TTL: cache miss (5m, anthropic)"
    assert "estimasi" in cache_ttl.format_cache_ttl_detail(
        status="hit",
        ttl_seconds=65,
        expires_at=165.0,
        label="65s",
        api="client_assumed",
        now=100.0,
    )
    assert (
        cache_ttl.format_cache_ttl_detail(
            status="disabled", ttl_seconds=0, expires_at=None
        )
        == "Cache TTL: nonaktif"
    )
    assert (
        cache_ttl.format_cache_ttl_detail(
            status="unknown", ttl_seconds=None, expires_at=None
        )
        == "Cache TTL: tidak diketahui"
    )

    assert (
        cache_ttl.format_cache_ttl_short(
            status="hit", expires_at=400.0, now=100.0
        )
        == "05:00"
    )
    assert (
        cache_ttl.format_cache_ttl_short(
            status="hit", expires_at=400.0, now=400.0
        )
        == "miss"
    )
    assert (
        cache_ttl.format_cache_ttl_short(
            status="disabled", expires_at=None
        )
        == "off"
    )
    assert (
        cache_ttl.format_cache_ttl_short(
            status="unknown", expires_at=None
        )
        == ""
    )


def test_anthropic_provider_config_ttl_validation_and_disable(tmp_path: Path) -> None:
    cfg = _config("anthropic", prompt_cache_ttl="1h")
    spec = resolve_provider(cfg, "anthropic")
    assert spec.cache_ttl_seconds == 3600
    assert spec.cache_ttl_label == "1h"
    assert spec.cache_ttl_api == "anthropic_ttl"
    assert spec.cache_ttl_value == "1h"

    disabled = resolve_provider(
        _config("anthropic", prompt_caching=False), "anthropic"
    )
    assert disabled.prompt_caching is False
    assert disabled.cache_ttl_api == "disabled"
    assert disabled.cache_ttl_seconds == 0
    assert disabled.cache_ttl_value is None

    bad = _config("anthropic", prompt_cache_ttl="30m")
    with pytest.raises(ConfigError, match="prompt_cache_ttl"):
        resolve_provider(bad, "anthropic")
    conflicting = _config(
        "anthropic",
        prompt_cache_ttl="5m",
        prompt_cache_retention="1h",
    )
    with pytest.raises(ConfigError, match="conflicts"):
        resolve_provider(conflicting, "anthropic")

    config_path = tmp_path / "bad-cache-ttl.json"
    raw = _config("anthropic", prompt_cache_ttl="30m")
    raw.pop("_env", None)
    config_path.write_text(json.dumps(raw), encoding="utf-8")
    with pytest.raises(ConfigError, match="prompt_cache_ttl"):
        load_config(config_path)


def test_anthropic_request_sends_sdk_ttl_and_tracks_hit_countdown(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = _apply_env(
        monkeypatch, _config("anthropic", prompt_cache_ttl="1h")
    )
    seen: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(json.loads(request.content.decode("utf-8")))
        return _anthropic_response(
            {
                "input_tokens": 20,
                "output_tokens": 15,
                "cache_read_input_tokens": 900,
                "cache_creation_input_tokens": 0,
            }
        )

    client = NineRouterClient(
        cfg,
        usage_db_path=tmp_path / "usage.db",
        vault=_vault(),
        transport=httpx.MockTransport(handler),
        retry_backoff_sec=0.0,
    )
    before = time.time()
    result = asyncio.run(
        client.chat(
            [{"role": "system", "content": "sys"}, {"role": "user", "content": "hi"}],
            request_id="req-ttl-anthropic",
            tools=[
                {
                    "type": "function",
                    "function": {
                        "name": "read_file",
                        "description": "read",
                        "parameters": {"type": "object", "properties": {}},
                    },
                }
            ],
        )
    )
    after = time.time()

    body = seen[0]
    assert body["cache_control"] == {"type": "ephemeral", "ttl": "1h"}
    assert body["tools"][-1]["cache_control"] == {
        "type": "ephemeral",
        "ttl": "1h",
    }
    usage = result.usage
    assert usage.cached_tokens == 900
    assert usage.cache_status == "hit"
    assert usage.cache_ttl_seconds == 3600
    assert usage.cache_ttl_label == "1h"
    assert usage.cache_ttl_api == "anthropic_ttl"
    assert usage.cache_expires_at is not None
    assert before + 3600 <= usage.cache_expires_at <= after + 3600
    assert result.cache_status == "hit"
    assert result.cache_ttl_seconds == 3600
    assert result.cache_expires_at == usage.cache_expires_at


def test_anthropic_request_marks_write_and_miss_and_respects_disable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = _apply_env(monkeypatch, _config("anthropic"))
    responses = [
        _anthropic_response(
            {
                "input_tokens": 10,
                "output_tokens": 5,
                "cache_read_input_tokens": 0,
                "cache_creation_input_tokens": 800,
            }
        ),
        _anthropic_response(
            {
                "input_tokens": 1000,
                "output_tokens": 5,
                "cache_read_input_tokens": 0,
                "cache_creation_input_tokens": 0,
            }
        ),
    ]

    def handler(request: httpx.Request) -> httpx.Response:
        return responses.pop(0)

    client = NineRouterClient(
        cfg,
        usage_db_path=tmp_path / "usage.db",
        vault=_vault(),
        transport=httpx.MockTransport(handler),
        retry_backoff_sec=0.0,
    )
    written = asyncio.run(
        client.chat([{"role": "user", "content": "write"}], request_id="req-write")
    )
    assert written.usage.cache_status == "written"
    assert written.usage.cache_ttl_seconds == 300
    assert written.usage.cache_expires_at is not None

    missed = asyncio.run(
        client.chat([{"role": "user", "content": "miss"}], request_id="req-miss")
    )
    assert missed.usage.cache_status == "miss"
    assert missed.usage.cache_ttl_seconds == 300
    assert missed.usage.cache_expires_at is None

    disabled_cfg = _apply_env(
        monkeypatch, _config("anthropic", prompt_caching=False)
    )
    seen: list[dict[str, Any]] = []

    def disabled_handler(request: httpx.Request) -> httpx.Response:
        seen.append(json.loads(request.content.decode("utf-8")))
        return _anthropic_response(
            {
                "input_tokens": 10,
                "output_tokens": 5,
                "cache_read_input_tokens": 500,
                "cache_creation_input_tokens": 0,
            }
        )

    disabled_client = NineRouterClient(
        disabled_cfg,
        usage_db_path=tmp_path / "usage-disabled.db",
        vault=_vault(),
        transport=httpx.MockTransport(disabled_handler),
        retry_backoff_sec=0.0,
    )
    disabled = asyncio.run(
        disabled_client.chat(
            [{"role": "user", "content": "off"}],
            request_id="req-disabled",
            tools=[
                {
                    "type": "function",
                    "function": {
                        "name": "read_file",
                        "description": "read",
                        "parameters": {"type": "object", "properties": {}},
                    },
                }
            ],
        )
    )
    assert "cache_control" not in seen[0]
    assert "cache_control" not in seen[0]["tools"][-1]
    assert disabled.usage.cache_status == "disabled"
    assert disabled.usage.cache_ttl_seconds == 0
    assert disabled.usage.cache_expires_at is None


@pytest.mark.parametrize(
    ("ttl", "expected_seconds", "expected_api", "expected_body_key"),
    [
        ("in_memory", 300, "openai_retention", "prompt_cache_retention"),
        ("24h", 86_400, "openai_retention", "prompt_cache_retention"),
        ("30m", 1800, "openai_options", "prompt_cache_options"),
        ("12h", 43_200, "openai_options", "prompt_cache_options"),
    ],
)
def test_openai_compatible_request_sends_sdk_retention_and_tracks_ttl(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    ttl: str,
    expected_seconds: int,
    expected_api: str,
    expected_body_key: str,
) -> None:
    cfg = _apply_env(monkeypatch, _config("openai", prompt_cache_ttl=ttl))
    seen: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(json.loads(request.content.decode("utf-8")))
        return _openai_response(
            {
                "prompt_tokens": 1500,
                "completion_tokens": 20,
                "prompt_tokens_details": {"cached_tokens": 1000},
            }
        )

    client = NineRouterClient(
        cfg,
        usage_db_path=tmp_path / "usage.db",
        vault=_vault(),
        transport=httpx.MockTransport(handler),
        retry_backoff_sec=0.0,
    )
    before = time.time()
    result = asyncio.run(
        client.chat(
            [{"role": "user", "content": "hello"}],
            request_id=f"req-openai-{ttl}",
        )
    )
    after = time.time()
    body = seen[0]
    assert "cache_control" not in body
    if expected_body_key == "prompt_cache_retention":
        assert body["prompt_cache_retention"] == ttl
        assert "prompt_cache_options" not in body
    else:
        assert body["prompt_cache_options"] == {"ttl": ttl}
        assert "prompt_cache_retention" not in body
    usage = result.usage
    assert usage.cache_status == "hit"
    assert usage.cache_ttl_seconds == expected_seconds
    assert usage.cache_ttl_api == expected_api
    assert usage.cache_expires_at is not None
    assert before + expected_seconds <= usage.cache_expires_at <= after + expected_seconds


def test_openai_compatible_default_and_deepseek_use_client_estimated_ttl(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    for provider in ("openai", "deepseek"):
        cfg = _apply_env(monkeypatch, _config(provider))
        seen: list[dict[str, Any]] = []

        def handler(request: httpx.Request) -> httpx.Response:
            seen.append(json.loads(request.content.decode("utf-8")))
            return _openai_response(
                {
                    "prompt_tokens": 200,
                    "completion_tokens": 10,
                    "prompt_tokens_details": {"cached_tokens": 100},
                }
            )

        client = NineRouterClient(
            cfg,
            usage_db_path=tmp_path / f"usage-{provider}.db",
            vault=_vault(),
            transport=httpx.MockTransport(handler),
            retry_backoff_sec=0.0,
        )
        result = asyncio.run(
            client.chat(
                [{"role": "user", "content": "hi"}],
                request_id=f"req-default-{provider}",
            )
        )
        assert "prompt_cache_retention" not in seen[0]
        assert "prompt_cache_options" not in seen[0]
        expected = 65 if provider == "deepseek" else 300
        assert result.usage.cache_ttl_seconds == expected
        assert result.usage.cache_ttl_api == "client_assumed"
        assert result.usage.cache_status == "hit"
        assert result.usage.cache_expires_at is not None


def test_meter_lines_count_down_then_report_miss() -> None:
    config = load_config(CONFIG_PATH)
    guard = BudgetGuard(config, usage_db_path=None)
    guard.start_turn()
    meter = MeterState(
        config=config,
        guard=guard,
        active_model_id="kenari/test-executor",
        context_limit=120_000,
        output_limit=16_000,
    )
    usage = UsageMetrics(
        input_tokens=1000,
        cached_tokens=400,
        cache_write_tokens=0,
        output_tokens=100,
        usage_status="exact",
        cache_status="hit",
        cache_ttl_seconds=300,
        cache_ttl_label="5m",
        cache_ttl_api="anthropic_ttl",
        cache_expires_at=1000.0,
    )
    meter.update(SimpleNamespace(usage=usage))
    assert meter.cache_status == "hit"

    lines = meter.lines(now=700.0)
    assert "Cache TTL: 05:00 tersisa (5m, anthropic)" in lines
    assert "Cache hit: 40.0%" in lines
    assert "Cache TTL: 00:01 tersisa (5m, anthropic)" in meter.lines(now=999.0)
    expired = meter.lines(now=1000.0)
    assert "Cache TTL: 00:00 (habis -> cache miss) (5m, anthropic)" in expired

    missed_usage = UsageMetrics(
        input_tokens=1000,
        cached_tokens=0,
        output_tokens=100,
        usage_status="exact",
        cache_status="miss",
        cache_ttl_seconds=300,
        cache_ttl_label="5m",
        cache_ttl_api="anthropic_ttl",
        cache_expires_at=None,
    )
    meter.update(SimpleNamespace(usage=missed_usage))
    assert "Cache TTL: cache miss (5m, anthropic)" in meter.lines()


def test_legacy_gateway_cache_ttl_config_is_validated() -> None:
    cfg = {
        "gateway": {
            "base_url": "http://localhost:20128/v1",
            "prompt_cache_ttl": "65s",
        },
        "models": {
            "planner": {
                "id": "p/model",
                "context_limit": 1000,
                "output_limit": 100,
            },
            "executor": {
                "id": "e/model",
                "context_limit": 1000,
                "output_limit": 100,
            },
        },
    }
    spec = resolve_provider(cfg)
    assert spec.cache_ttl_seconds == 65
    assert spec.cache_ttl_api == "client_assumed"
    assert spec.cache_ttl_value is None

    bad = {
        **cfg,
        "gateway": {
            "base_url": "http://localhost:20128/v1",
            "prompt_cache_ttl": "not-a-ttl",
        },
    }
    with pytest.raises(ConfigError, match="prompt_cache_ttl"):
        resolve_provider(bad)


def test_make_usage_event_carries_cache_ttl_state() -> None:
    from delta_harness.tui import adapter as tui_adapter

    vault = _vault()
    usage = UsageMetrics(
        input_tokens=1000,
        cached_tokens=400,
        output_tokens=100,
        usage_status="exact",
        cache_status="hit",
        cache_ttl_seconds=300,
        cache_ttl_label="5m",
        cache_ttl_api="anthropic_ttl",
        cache_expires_at=1000.0,
    )
    meter = SimpleNamespace(
        cost_unknown=False,
        session_cost_idr=1.0,
        last_usage_status="exact",
        cache_status="hit",
        cache_ttl_seconds=300,
        cache_ttl_label="5m",
        cache_ttl_api="anthropic_ttl",
        cache_expires_at=1000.0,
        lines=lambda _usage: ["Cache TTL: 05:00 tersisa (5m, anthropic)"],
    )
    session = SimpleNamespace(
        config={"models": {"executor": {"id": "m", "currency": "IDR"}}},
        active_model_id="m",
        lane="executor",
        binding=SimpleNamespace(context_limit=100_000, output_limit=8_000),
        meter=meter,
        guard=SimpleNamespace(
            turns_used=1,
            max_turns_per_task=30,
            task_budget_used=100.0,
            max_tokens_per_task=500_000,
        ),
    )
    event = tui_adapter.make_usage_event(vault, session, usage)
    assert event.cache_status is not None and event.cache_status.text == "hit"
    assert event.cache_ttl_seconds == 300
    assert event.cache_ttl_label is not None and event.cache_ttl_label.text == "5m"
    assert event.cache_ttl_api is not None
    assert event.cache_ttl_api.text == "anthropic_ttl"
    assert event.cache_expires_at == 1000.0


def test_tui_usage_event_shows_live_countdown_and_expiry_miss() -> None:
    vault = _vault()
    state = CockpitState()
    expiry = 1000.0
    reduce_event(
        state,
        ev.UsageEvent(
            model_id=vault.scrub("m/x"),
            lane=vault.scrub("executor"),
            usage_status=vault.scrub("exact"),
            input_tokens=1000,
            cached_tokens=400,
            output_tokens=100,
            context_limit=120_000,
            output_limit=16_000,
            turns_used=1,
            max_turns_per_task=30,
            task_budget_used=100.0,
            max_tokens_per_task=500_000,
            session_cost_idr=1.0,
            cost_unknown=False,
            currency=vault.scrub("IDR"),
            meter_lines=(vault.scrub("Cache TTL: 05:00 tersisa (5m, anthropic)"),),
            cache_status=vault.scrub("hit"),
            cache_ttl_seconds=300,
            cache_ttl_label=vault.scrub("5m"),
            cache_ttl_api=vault.scrub("anthropic_ttl"),
            cache_expires_at=expiry,
        ),
    )
    assert state.cache_status == "hit"
    assert state.cache_ttl_seconds == 300
    assert state.cache_ttl_label == "5m"
    assert state.cache_ttl_api == "anthropic_ttl"
    assert state.cache_expires_at == expiry

    assert render._format_cache(state, now=700.0) == "cache 40% 05:00"
    assert render._format_cache(state, now=1000.0) == "cache 40% miss"
    wide = str(render.render_status_bar(state, width=160, now=700.0))
    assert "cache 40%" in wide
    assert "cache 40% (05:00)" in wide

    # A response with no cache hit/write is reported as a cache miss.
    reduce_event(
        state,
        ev.UsageEvent(
            model_id=vault.scrub("m/x"),
            lane=vault.scrub("executor"),
            usage_status=vault.scrub("exact"),
            input_tokens=1000,
            cached_tokens=0,
            output_tokens=100,
            context_limit=120_000,
            output_limit=16_000,
            turns_used=2,
            max_turns_per_task=30,
            task_budget_used=200.0,
            max_tokens_per_task=500_000,
            session_cost_idr=2.0,
            cost_unknown=False,
            currency=vault.scrub("IDR"),
            meter_lines=(vault.scrub("Cache TTL: cache miss (5m, anthropic)"),),
            cache_status=vault.scrub("miss"),
            cache_ttl_seconds=300,
            cache_ttl_label=vault.scrub("5m"),
            cache_ttl_api=vault.scrub("anthropic_ttl"),
            cache_expires_at=None,
        ),
    )
    assert state.cache_status == "miss"
    assert state.cache_expires_at is None
    assert "cache 0% (miss)" in str(render.render_status_bar(state, width=160))


def test_tui_tick_marks_idle_expired_cache_as_miss_once() -> None:
    from delta_harness.tui.app import CockpitApp

    class _Stub:
        _unmounting = False
        _spinner_index = 0
        SPINNER_FRAMES = "|/-\\"

        def __init__(self) -> None:
            self.state = SimpleNamespace(
                busy=False,
                cache_status="hit",
                cache_expires_at=time.time() - 1.0,
            )
            self.updates = 0

        def _update_activity_widgets(self) -> None:
            self.updates += 1

    stub = _Stub()
    CockpitApp._tick(stub)  # type: ignore[arg-type]
    assert stub.state.cache_status == "expired"
    assert stub.updates == 1
    # Subsequent ticks while idle stop redrawing once the expiry was rendered.
    CockpitApp._tick(stub)  # type: ignore[arg-type]
    assert stub.updates == 1
