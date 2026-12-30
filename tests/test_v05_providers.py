"""Tests for v0.5 providers, bindings and cross-provider fallback (A2/A3/A6)."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

import httpx
import pytest

from delta_harness.compiler.vault import LocalTokenVault
from delta_harness.config import ConfigError, load_config
from delta_harness.ledger import db
from delta_harness.providers import (
    PROVIDER_PRESETS,
    is_official_or_local_host,
    resolve_provider,
)
from delta_harness.router import NineRouterClient, resolve_model_binding

CONFIG_PATH = Path(__file__).resolve().parent / "fixtures" / "harness.config.json"


def _config(two_providers: bool = False) -> dict[str, Any]:
    providers: dict[str, Any] = {
        "9router": {
            "preset": "9router",
            "type": "openai-compatible",
            "base_url": "http://localhost:20128/v1",
            "api_key": "{env:NINE_ROUTER_API_KEY}",
        },
        "anthropic": {
            "preset": "anthropic",
            "type": "anthropic",
            "base_url": "https://api.anthropic.com",
            "api_key": "{env:ANTHROPIC_API_KEY}",
        },
        "openai": {
            "preset": "openai",
            "type": "openai-compatible",
            "base_url": "https://api.openai.com/v1",
            "api_key": "{env:OPENAI_API_KEY}",
        },
        "custom": {
            "type": "openai-compatible",
            "base_url": "http://localhost:9999/v1",
            "api_key": "literal-test-key-1234567890",
            "gateway_prompt_buffer_tokens": 50,
        },
    }
    if not two_providers:
        providers = {"9router": providers["9router"], "anthropic": providers["anthropic"]}
    return {
        "providers": providers,
        "models": {
            "default_single_lane_role": "executor",
            "planner": {
                "provider": "9router",
                "id": "p/planner",
                "context_limit": 100000,
                "output_limit": 8000,
                "reasoning_effort": "high",
                "fallback": {"provider": "anthropic", "id": "claude-fallback"},
            },
            "executor": {
                "provider": "anthropic",
                "id": "claude-main",
                "context_limit": 200000,
                "output_limit": 16000,
                "reasoning_effort": "low",
            },
            "worker_free": ["free-a"],
        },
    }


def test_presets_cover_requested_providers_with_official_endpoints() -> None:
    for name in (
        "9router",
        "openai",
        "anthropic",
        "gemini",
        "openrouter",
        "deepseek",
        "groq",
        "mistral",
        "ollama",
        "custom",
    ):
        assert name in PROVIDER_PRESETS
    assert PROVIDER_PRESETS["openai"].base_url == "https://api.openai.com/v1"
    assert PROVIDER_PRESETS["anthropic"].base_url == "https://api.anthropic.com"
    assert PROVIDER_PRESETS["anthropic"].protocol == "anthropic"
    assert (
        PROVIDER_PRESETS["gemini"].base_url
        == "https://generativelanguage.googleapis.com/v1beta/openai"
    )
    assert PROVIDER_PRESETS["openrouter"].base_url == "https://openrouter.ai/api/v1"
    assert PROVIDER_PRESETS["deepseek"].base_url == "https://api.deepseek.com"
    assert PROVIDER_PRESETS["groq"].base_url == "https://api.groq.com/openai/v1"
    assert PROVIDER_PRESETS["mistral"].base_url == "https://api.mistral.ai/v1"
    assert PROVIDER_PRESETS["ollama"].base_url == "http://localhost:11434/v1"
    assert PROVIDER_PRESETS["9router"].prompt_buffer_tokens == 2000
    for name in ("openai", "anthropic", "gemini", "openrouter", "deepseek", "groq", "mistral"):
        assert PROVIDER_PRESETS[name].prompt_buffer_tokens == 0
    assert is_official_or_local_host("api.openai.com", official_hosts=("api.openai.com",))
    assert is_official_or_local_host("localhost")
    assert not is_official_or_local_host(
        "evil.example.com", official_hosts=("api.openai.com",)
    )


def test_resolve_provider_preset_and_custom_override() -> None:
    cfg = _config(two_providers=True)
    anthropic = resolve_provider(cfg, "anthropic")
    assert anthropic.protocol == "anthropic"
    assert anthropic.base_url == "https://api.anthropic.com"
    assert anthropic.api_key_ref == "{env:ANTHROPIC_API_KEY}"
    assert anthropic.gateway_prompt_buffer_tokens == 0
    assert anthropic.anthropic_version

    custom = resolve_provider(cfg, "custom")
    assert custom.protocol == "openai-compatible"
    assert custom.gateway_prompt_buffer_tokens == 50
    assert custom.api_key_ref == "literal-test-key-1234567890"

    nine = resolve_provider(cfg, "9router")
    assert nine.gateway_prompt_buffer_tokens == 2000


def test_binding_resolution_with_provider_and_cross_provider_fallback() -> None:
    cfg = _config()
    executor = resolve_model_binding(cfg, "executor")
    assert executor.model_id == "claude-main"
    assert executor.provider == "anthropic"
    assert executor.provider_key == "anthropic"
    assert executor.protocol == "anthropic"
    assert executor.base_url == "https://api.anthropic.com"
    assert executor.prompt_buffer_tokens == 0
    assert executor.context_limit == 200000
    assert executor.output_limit == 16000

    planner_fallback = resolve_model_binding(cfg, "planner", use_fallback=True)
    assert planner_fallback.agent_tier == "fallback"
    assert planner_fallback.model_id == "claude-fallback"
    assert planner_fallback.provider_key == "anthropic"
    assert planner_fallback.protocol == "anthropic"


def test_binding_validation_errors() -> None:
    base = load_config(CONFIG_PATH)
    with pytest.raises(ConfigError):
        # providers config requires provider on bindings
        bad = {
            "providers": {"x": {"type": "openai-compatible", "base_url": "https://x.test/v1"}},
            "models": {
                "planner": {"id": "p", "context_limit": 10, "output_limit": 5},
                "executor": {"id": "e", "context_limit": 10, "output_limit": 5, "provider": "x"},
            },
        }
        from delta_harness.config import _validate_config

        _validate_config(bad, path=Path("bad.json"))
    with pytest.raises(ConfigError):
        from delta_harness.config import _validate_config

        _validate_config(
            {
                "providers": {"x": {"type": "openai-compatible", "base_url": "https://x.test/v1"}},
                "models": {
                    "planner": {"id": "p", "context_limit": 10, "output_limit": 5, "provider": "missing"},
                    "executor": {"id": "e", "context_limit": 10, "output_limit": 5, "provider": "x"},
                },
            },
            path=Path("bad.json"),
        )
    with pytest.raises(ConfigError):
        from delta_harness.config import _validate_config

        _validate_config(
            {
                "providers": {"x": {"type": "openai-compatible", "base_url": "https://x.test/v1"}},
                "models": {
                    "planner": {
                        "id": "p",
                        "context_limit": 10,
                        "output_limit": 5,
                        "provider": "x",
                        "reasoning_effort": "extreme",
                    },
                    "executor": {"id": "e", "context_limit": 10, "output_limit": 5, "provider": "x"},
                },
            },
            path=Path("bad.json"),
        )
    assert callable(load_config)


def test_anthropic_non_stream_request_headers_body_and_cache_usage(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("ANTHROPIC_API_KEY", "anthropic-test-key-1234567890")
    cfg = _config()
    seen: list[dict[str, Any]] = []
    headers_seen: list[dict[str, str]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(json.loads(request.content.decode("utf-8")))
        headers_seen.append(dict(request.headers))
        return httpx.Response(
            200,
            json={
                "id": "msg_1",
                "type": "message",
                "role": "assistant",
                "model": "claude-main",
                "content": [{"type": "text", "text": "hello from claude"}],
                "stop_reason": "end_turn",
                "usage": {
                    "input_tokens": 20,
                    "output_tokens": 15,
                    "cache_read_input_tokens": 800,
                    "cache_creation_input_tokens": 200,
                },
            },
        )

    client = NineRouterClient(
        cfg,
        usage_db_path=tmp_path / "usage.db",
        vault=LocalTokenVault(include_repo_git_shas=False, include_lockfile_hashes=False),
        transport=httpx.MockTransport(handler),
        retry_backoff_sec=0.0,
    )
    result = asyncio.run(
        client.chat(
            [
                {"role": "system", "content": "sys"},
                {"role": "user", "content": "hello"},
            ],
            request_id="req-anthropic-nonstream",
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
    assert result.content == "hello from claude"
    assert result.provider == "anthropic"
    request = seen[0]
    assert request["model"] == "claude-main"
    assert request["max_tokens"] == 16000
    assert request["system"] == "sys"
    assert request["messages"] == [{"role": "user", "content": "hello"}]
    assert request["tools"][0]["name"] == "read_file"
    assert request["tools"][0]["input_schema"]["type"] == "object"
    assert request["cache_control"] == {"type": "ephemeral", "ttl": "5m"}
    assert request["tools"][0]["cache_control"] == {
        "type": "ephemeral",
        "ttl": "5m",
    }
    headers = headers_seen[0]
    assert headers.get("x-api-key") == "anthropic-test-key-1234567890"
    assert "auth" not in headers.get("authorization", "").lower()
    assert headers.get("anthropic-version")
    assert result.usage.raw_input_tokens == 1020
    assert result.usage.input_tokens == 1020
    assert result.usage.cached_tokens == 800
    assert result.usage.cache_write_tokens == 200
    assert result.usage.t_miss == 20
    assert result.usage.gateway_buffer_applied == 0
    assert result.usage.usage_status == "exact"
    # key never persisted
    conn = db.connect(tmp_path / "usage.db")
    try:
        dump = "\n".join(str(tuple(row)) for row in conn.execute("SELECT * FROM llm_usage_events"))
    finally:
        conn.close()
    assert "anthropic-test-key-1234567890" not in dump


def test_anthropic_streaming_tool_use_and_usage(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("ANTHROPIC_API_KEY", "anthropic-test-key-1234567890")
    cfg = _config()
    events = [
        {
            "type": "message_start",
            "message": {
                "id": "msg_stream",
                "type": "message",
                "role": "assistant",
                "model": "claude-main",
                "content": [],
                "usage": {
                    "input_tokens": 10,
                    "output_tokens": 1,
                    "cache_read_input_tokens": 900,
                    "cache_creation_input_tokens": 0,
                },
            },
        },
        {
            "type": "content_block_start",
            "index": 0,
            "content_block": {"type": "text", "text": ""},
        },
        {
            "type": "content_block_delta",
            "index": 0,
            "delta": {"type": "text_delta", "text": "Hi "},
        },
        {
            "type": "content_block_delta",
            "index": 0,
            "delta": {"type": "text_delta", "text": "there"},
        },
        {"type": "content_block_stop", "index": 0},
        {
            "type": "content_block_start",
            "index": 1,
            "content_block": {
                "type": "tool_use",
                "id": "toolu_1",
                "name": "read_file",
                "input": {},
            },
        },
        {
            "type": "content_block_delta",
            "index": 1,
            "delta": {"type": "input_json_delta", "partial_json": '{"path": "a.py"}'},
        },
        {"type": "content_block_stop", "index": 1},
        {
            "type": "message_delta",
            "delta": {"stop_reason": "tool_use"},
            "usage": {"output_tokens": 30},
        },
        {"type": "message_stop"},
    ]

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        assert body["stream"] is True
        chunks = []
        for event in events:
            chunks.append(
                f"event: {event['type']}\ndata: {json.dumps(event)}\n\n"
            )
        return httpx.Response(
            200,
            content="".join(chunks).encode("utf-8"),
            headers={"content-type": "text/event-stream"},
        )

    deltas: list[str] = []
    client = NineRouterClient(
        cfg,
        usage_db_path=tmp_path / "usage.db",
        vault=LocalTokenVault(include_repo_git_shas=False, include_lockfile_hashes=False),
        transport=httpx.MockTransport(handler),
        retry_backoff_sec=0.0,
    )
    result = asyncio.run(
        client.chat(
            [{"role": "user", "content": "use tool"}],
            request_id="req-anthropic-stream",
            on_delta=deltas.append,
        )
    )
    assert deltas == ["Hi ", "there"]
    assert result.content == "Hi there"
    assert result.finish_reason == "tool_use"
    assert result.tool_calls and result.tool_calls[0]["id"] == "toolu_1"
    assert result.tool_calls[0]["function"]["name"] == "read_file"
    assert json.loads(result.tool_calls[0]["function"]["arguments"]) == {"path": "a.py"}
    assert result.usage.input_tokens == 910
    assert result.usage.cached_tokens == 900
    assert result.usage.output_tokens == 30


def test_openai_compatible_custom_provider_and_cross_provider_fallback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("ANTHROPIC_API_KEY", "anthropic-test-key-1234567890")
    cfg = _config(two_providers=True)
    # executor on anthropic fails with HTTP 500, fallback custom via dict
    cfg["models"]["executor"]["fallback"] = {"provider": "custom", "id": "custom-model"}
    calls: list[tuple[str, str, dict[str, str]]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(
            (
                str(request.url),
                request.headers.get("authorization", ""),
                json.loads(request.content.decode("utf-8")),
            )
        )
        if "anthropic.com" in str(request.url):
            return httpx.Response(500, json={"error": {"message": "boom"}})
        return httpx.Response(
            200,
            json={
                "id": "chat-custom",
                "model": "custom-model",
                "choices": [
                    {
                        "message": {"role": "assistant", "content": "from custom"},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {
                    "prompt_tokens": 150,
                    "completion_tokens": 10,
                    "prompt_tokens_details": {"cached_tokens": 50},
                },
            },
        )

    client = NineRouterClient(
        cfg,
        usage_db_path=tmp_path / "usage.db",
        vault=LocalTokenVault(include_repo_git_shas=False, include_lockfile_hashes=False),
        transport=httpx.MockTransport(handler),
        retry_backoff_sec=0.0,
        max_retries=0,
    )
    result = asyncio.run(
        client.chat(
            [{"role": "user", "content": "hi"}],
            request_id="req-cross-fallback",
        )
    )
    assert result.content == "from custom"
    assert result.fallback_used is True
    assert result.provider == "custom"
    assert len(calls) == 2
    assert calls[0][0] == "https://api.anthropic.com/v1/messages"
    assert calls[1][0] == "http://localhost:9999/v1/chat/completions"
    assert calls[1][1] == "Bearer literal-test-key-1234567890"
    # custom provider has explicit buffer 50
    assert result.usage.input_tokens == 100
    assert result.usage.gateway_buffer_applied == 50
    assert result.usage.cached_tokens == 50


def test_per_provider_buffer_defaults_zero_outside_9router(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "openai-test-key-1234567890")
    cfg = {
        "providers": {
            "9router": {
                "preset": "9router",
                "type": "openai-compatible",
                "base_url": "http://localhost:20128/v1",
                "api_key": "{env:NINE_ROUTER_API_KEY}",
            },
            "openai": {
                "preset": "openai",
                "type": "openai-compatible",
                "base_url": "https://api.openai.com/v1",
                "api_key": "{env:OPENAI_API_KEY}",
            },
        },
        "runtime": {"gateway_prompt_buffer_tokens": 9999},
        "models": {
            "planner": {
                "provider": "9router",
                "id": "p",
                "context_limit": 10000,
                "output_limit": 1000,
            },
            "executor": {
                "provider": "openai",
                "id": "gpt-x",
                "context_limit": 10000,
                "output_limit": 1000,
            },
        },
    }
    assert resolve_model_binding(cfg, "planner").prompt_buffer_tokens == 2000
    assert resolve_model_binding(cfg, "executor").prompt_buffer_tokens == 0

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "id": "o1",
                "model": "gpt-x",
                "choices": [
                    {"message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}
                ],
                "usage": {"prompt_tokens": 120, "completion_tokens": 5},
            },
        )

    client = NineRouterClient(
        cfg,
        usage_db_path=tmp_path / "usage.db",
        vault=LocalTokenVault(include_repo_git_shas=False, include_lockfile_hashes=False),
        transport=httpx.MockTransport(handler),
        retry_backoff_sec=0.0,
    )
    result = asyncio.run(client.chat([{"role": "user", "content": "hi"}], request_id="req-openai"))
    assert result.usage.raw_input_tokens == 120
    assert result.usage.gateway_buffer_applied == 0
    assert result.usage.input_tokens == 120


def test_legacy_gateway_config_still_works() -> None:
    cfg = load_config(CONFIG_PATH)
    binding = resolve_model_binding(cfg, "executor")
    assert binding.provider == "kenari"
    assert binding.protocol == "openai-compatible"
    assert binding.base_url == "http://localhost:20128/v1"
    assert binding.prompt_buffer_tokens == 2000
