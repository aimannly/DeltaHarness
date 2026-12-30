"""Tests for provider/model-aware reasoning effort planning (FR effort)."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

import httpx
import pytest

from delta_harness import reasoning
from delta_harness.cli import HarnessSession
from delta_harness.compiler.vault import LocalTokenVault
from delta_harness.config import ConfigError, load_config, parse_jsonc
from delta_harness.router import NineRouterClient


def _caps(
    preset: str | None,
    model: str,
    *,
    protocol: str = "openai-compatible",
    legacy_gateway: bool = False,
) -> reasoning.ReasoningCapabilities:
    return reasoning.resolve_reasoning_capabilities(
        provider_preset=preset,
        model_id=model,
        protocol=protocol,
        legacy_gateway=legacy_gateway,
    )


def _plan(
    preset: str | None,
    model: str,
    level: str | None,
    *,
    protocol: str = "openai-compatible",
    legacy_gateway: bool = False,
) -> reasoning.ReasoningPlan:
    return reasoning.plan_reasoning(
        level,
        _caps(preset, model, protocol=protocol, legacy_gateway=legacy_gateway),
        model_id=model,
    )


def _vault() -> LocalTokenVault:
    return LocalTokenVault(
        include_repo_git_shas=False,
        include_lockfile_hashes=False,
    )


def _dummy_key(prefix: str = "test") -> str:
    return f"{prefix}-" + "k" * 24


def test_normalize_requested_levels_and_legacy_aliases() -> None:
    for level in reasoning.CANONICAL_LEVELS:
        assert reasoning.normalize_requested(level) == level
        assert reasoning.normalize_requested(level.upper()) == level
    assert reasoning.normalize_requested(None) is None
    assert reasoning.normalize_requested("") is None
    assert reasoning.normalize_requested("auto") is None
    assert reasoning.normalize_requested("minimal") == "low"
    with pytest.raises(ValueError):
        reasoning.normalize_requested("extreme")
    assert set(reasoning.CANONICAL_LEVELS) == {
        "none",
        "low",
        "medium",
        "high",
        "xhigh",
        "max",
    }


def test_config_validation_accepts_canonical_max_and_legacy_values(
    tmp_path: Path,
) -> None:
    for value in [
        "none",
        "low",
        "medium",
        "high",
        "xhigh",
        "max",
        "minimal",
        "auto",
        " MAX ",
    ]:
        cfg_path = tmp_path / f"cfg-{value.strip().replace(' ', '-')}.json"
        cfg_path.write_text(
            json.dumps(
                {
                    "providers": {
                        "x": {
                            "type": "openai-compatible",
                            "base_url": "https://x.test/v1",
                        }
                    },
                    "models": {
                        "planner": {
                            "id": "p",
                            "provider": "x",
                            "context_limit": 10,
                            "output_limit": 5,
                            "reasoning_effort": value,
                        },
                        "executor": {
                            "id": "e",
                            "provider": "x",
                            "context_limit": 10,
                            "output_limit": 5,
                            "reasoning_effort": value,
                        },
                    },
                }
            ),
            encoding="utf-8",
        )
        loaded = load_config(cfg_path)
        assert loaded["models"]["executor"]["reasoning_effort"] == value
    bad_path = tmp_path / "bad.json"
    bad_path.write_text(
        json.dumps(
            {
                "providers": {
                    "x": {
                        "type": "openai-compatible",
                        "base_url": "https://x.test/v1",
                    }
                },
                "models": {
                    "planner": {
                        "id": "p",
                        "provider": "x",
                        "context_limit": 10,
                        "output_limit": 5,
                        "reasoning_effort": "extreme",
                    },
                    "executor": {
                        "id": "e",
                        "provider": "x",
                        "context_limit": 10,
                        "output_limit": 5,
                    },
                },
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ConfigError):
        load_config(bad_path)


def test_passthrough_providers_forward_all_six_levels() -> None:
    for preset, legacy in [
        ("9router", False),
        ("custom", False),
        (None, False),
        (None, True),
    ]:
        caps = _caps(preset, "anything-model", legacy_gateway=legacy)
        assert caps.supported == reasoning.CANONICAL_LEVELS
        for level in reasoning.CANONICAL_LEVELS:
            plan = _plan(preset, "anything-model", level, legacy_gateway=legacy)
            assert plan.effective == level
            assert plan.fields == {"reasoning_effort": level}
            assert plan.note == ""


def test_default_unset_or_auto_plan_sends_no_field() -> None:
    for same in (None, "auto"):
        plan = _plan("openai", "gpt-5.2", same)
        assert plan.requested is None
        assert plan.effective is None
        assert plan.fields == {}
        assert "supported" in reasoning.describe_plan(plan)


@pytest.mark.parametrize(
    ("model", "level", "expected_effective", "expected_fields"),
    [
        ("gpt-5.2", "none", "none", {"reasoning_effort": "none"}),
        ("gpt-5.2", "xhigh", "xhigh", {"reasoning_effort": "xhigh"}),
        ("gpt-5.2", "max", "xhigh", {"reasoning_effort": "xhigh"}),
        ("gpt-5.2-codex", "max", "xhigh", {"reasoning_effort": "xhigh"}),
        ("gpt-5.1", "none", "none", {"reasoning_effort": "none"}),
        ("gpt-5.1", "xhigh", "high", {"reasoning_effort": "high"}),
        ("gpt-5.1", "max", "high", {"reasoning_effort": "high"}),
        ("gpt-5", "none", "low", {"reasoning_effort": "low"}),
        ("gpt-5-mini", "max", "high", {"reasoning_effort": "high"}),
        ("gpt-6", "none", "low", {"reasoning_effort": "low"}),
        ("gpt-6", "xhigh", "xhigh", {"reasoning_effort": "xhigh"}),
        ("gpt-6", "max", "xhigh", {"reasoning_effort": "xhigh"}),
        ("o3", "none", "low", {"reasoning_effort": "low"}),
        ("o4-mini", "max", "high", {"reasoning_effort": "high"}),
        ("o1-mini", "high", None, {}),
        ("gpt-4o", "high", None, {}),
        ("gpt-4.1", "high", None, {}),
        ("gpt-3.5-turbo", "high", None, {}),
    ],
)
def test_openai_model_adaptation(
    model: str,
    level: str,
    expected_effective: str | None,
    expected_fields: dict[str, Any],
) -> None:
    plan = _plan("openai", model, level)
    assert plan.effective == expected_effective
    assert dict(plan.fields) == expected_fields
    if expected_effective is None:
        assert "tidak" in plan.note.lower()


def test_openai_supported_levels_by_model_family() -> None:
    assert _caps("openai", "gpt-5.2").supported == (
        "none",
        "low",
        "medium",
        "high",
        "xhigh",
    )
    assert _caps("openai", "gpt-5.1").supported == (
        "none",
        "low",
        "medium",
        "high",
    )
    assert _caps("openai", "gpt-5").supported == ("low", "medium", "high")
    assert _caps("openai", "gpt-6").supported == (
        "low",
        "medium",
        "high",
        "xhigh",
    )
    assert _caps("openai", "gpt-4o").supported == ()


@pytest.mark.parametrize(
    ("model", "level", "expected_effective", "expected_fields", "expected_supported"),
    [
        (
            "claude-opus-4-6",
            "high",
            "high",
            {
                "output_config": {"effort": "high"},
                "thinking": {"type": "adaptive"},
            },
            ("none", "low", "medium", "high", "max"),
        ),
        (
            "claude-opus-4-6",
            "xhigh",
            "high",
            {
                "output_config": {"effort": "high"},
                "thinking": {"type": "adaptive"},
            },
            ("none", "low", "medium", "high", "max"),
        ),
        (
            "claude-sonnet-4-6",
            "none",
            "none",
            {"thinking": {"type": "disabled"}},
            ("none", "low", "medium", "high", "max"),
        ),
        (
            "claude-sonnet-4-6",
            "max",
            "max",
            {
                "output_config": {"effort": "max"},
                "thinking": {"type": "adaptive"},
            },
            ("none", "low", "medium", "high", "max"),
        ),
        (
            "claude-opus-4-7",
            "xhigh",
            "xhigh",
            {
                "output_config": {"effort": "xhigh"},
                "thinking": {"type": "adaptive"},
            },
            ("none", "low", "medium", "high", "xhigh", "max"),
        ),
        (
            "claude-opus-4-8",
            "none",
            "none",
            {"thinking": {"type": "disabled"}},
            ("none", "low", "medium", "high", "xhigh", "max"),
        ),
        (
            "claude-opus-5-5",
            "none",
            "low",
            {"output_config": {"effort": "low"}},
            ("low", "medium", "high", "xhigh", "max"),
        ),
        (
            "claude-opus-5-6",
            "max",
            "max",
            {"output_config": {"effort": "max"}},
            ("low", "medium", "high", "xhigh", "max"),
        ),
        (
            "claude-sonnet-5-5",
            "none",
            "low",
            {"output_config": {"effort": "low"}},
            ("low", "medium", "high", "xhigh", "max"),
        ),
        (
            "claude-sonnet-5-6",
            "xhigh",
            "xhigh",
            {"output_config": {"effort": "xhigh"}},
            ("low", "medium", "high", "xhigh", "max"),
        ),
        (
            "claude-fable-5-2",
            "none",
            "low",
            {"output_config": {"effort": "low"}},
            ("low", "medium", "high", "xhigh", "max"),
        ),
        (
            "claude-mythos-5",
            "max",
            "max",
            {"output_config": {"effort": "max"}},
            ("low", "medium", "high", "xhigh", "max"),
        ),
        (
            "claude-3-7-sonnet-20250219",
            "none",
            "none",
            {"thinking": {"type": "disabled"}},
            ("none",),
        ),
        (
            "claude-3-7-sonnet-20250219",
            "high",
            None,
            {},
            ("none",),
        ),
        (
            "claude-3-5-sonnet-20241022",
            "high",
            None,
            {},
            (),
        ),
        (
            "claude-2.1",
            "high",
            None,
            {},
            (),
        ),
        (
            "claude-main",
            "low",
            "low",
            {"output_config": {"effort": "low"}},
            ("low", "medium", "high"),
        ),
        (
            "claude-main",
            "none",
            "low",
            {"output_config": {"effort": "low"}},
            ("low", "medium", "high"),
        ),
        (
            "claude-main",
            "max",
            "high",
            {"output_config": {"effort": "high"}},
            ("low", "medium", "high"),
        ),
    ],
)
def test_anthropic_model_adaptation(
    model: str,
    level: str,
    expected_effective: str | None,
    expected_fields: dict[str, Any],
    expected_supported: tuple[str, ...],
) -> None:
    plan = _plan("anthropic", model, level, protocol="anthropic")
    assert plan.supported == expected_supported
    assert plan.effective == expected_effective
    assert dict(plan.fields) == expected_fields


@pytest.mark.parametrize(
    ("model", "level", "expected_effective", "expected_fields", "expected_supported"),
    [
        (
            "gemini-2.5-flash",
            "none",
            "none",
            {"reasoning_effort": "none"},
            ("none", "low", "medium", "high"),
        ),
        (
            "gemini-2.5-flash",
            "max",
            "high",
            {"reasoning_effort": "high"},
            ("none", "low", "medium", "high"),
        ),
        (
            "gemini-2.5-pro",
            "none",
            "low",
            {"reasoning_effort": "low"},
            ("low", "medium", "high"),
        ),
        (
            "gemini-2.5-pro",
            "xhigh",
            "high",
            {"reasoning_effort": "high"},
            ("low", "medium", "high"),
        ),
        (
            "gemini-3-flash-preview",
            "none",
            "low",
            {"reasoning_effort": "low"},
            ("low", "medium", "high"),
        ),
        (
            "gemini-3-flash-preview",
            "max",
            "high",
            {"reasoning_effort": "high"},
            ("low", "medium", "high"),
        ),
        (
            "gemini-3-pro-preview",
            "none",
            "low",
            {"reasoning_effort": "low"},
            ("low", "high"),
        ),
        (
            "gemini-3-pro-preview",
            "medium",
            "high",
            {"reasoning_effort": "high"},
            ("low", "high"),
        ),
        (
            "gemini-3-pro-preview",
            "xhigh",
            "high",
            {"reasoning_effort": "high"},
            ("low", "high"),
        ),
        (
            "gemini-3-pro",
            "max",
            "high",
            {"reasoning_effort": "high"},
            ("low", "high"),
        ),
        (
            "gemini-3.1-flash-lite",
            "none",
            "low",
            {"reasoning_effort": "low"},
            ("low", "medium", "high"),
        ),
        (
            "gemini-4-neon",
            "xhigh",
            "xhigh",
            {"reasoning_effort": "xhigh"},
            ("low", "medium", "high", "xhigh"),
        ),
        (
            "gemini-4-hydrogen",
            "max",
            "xhigh",
            {"reasoning_effort": "xhigh"},
            ("low", "medium", "high", "xhigh"),
        ),
        (
            "gemini-helium",
            "none",
            "low",
            {"reasoning_effort": "low"},
            ("low", "medium", "high", "xhigh"),
        ),
        (
            "gemini-4-carbon",
            "max",
            "high",
            {"reasoning_effort": "high"},
            ("low", "medium", "high"),
        ),
        (
            "gemini-2.0-flash",
            "high",
            None,
            {},
            (),
        ),
    ],
)
def test_gemini_model_adaptation(
    model: str,
    level: str,
    expected_effective: str | None,
    expected_fields: dict[str, Any],
    expected_supported: tuple[str, ...],
) -> None:
    plan = _plan("gemini", model, level)
    assert plan.supported == expected_supported
    assert plan.effective == expected_effective
    assert dict(plan.fields) == expected_fields


def test_deepseek_openai_and_anthropic_wire_adaptation() -> None:
    openai_caps = _caps("deepseek", "deepseek-chat")
    assert openai_caps.supported == ("none", "low", "high", "max")
    assert _plan("deepseek", "deepseek-chat", "none").fields == {
        "reasoning_effort": "none"
    }
    assert _plan("deepseek", "deepseek-chat", "medium").fields == {
        "reasoning_effort": "high"
    }
    assert _plan("deepseek", "deepseek-chat", "xhigh").fields == {
        "reasoning_effort": "high"
    }
    assert _plan("deepseek", "deepseek-chat", "max").fields == {
        "reasoning_effort": "max"
    }

    anthropic_plan = _plan(
        "deepseek", "deepseek-chat", "none", protocol="anthropic"
    )
    assert anthropic_plan.supported == ("low", "high", "max")
    assert anthropic_plan.effective == "low"
    assert anthropic_plan.fields == {"output_config": {"effort": "low"}}
    medium = _plan("deepseek", "deepseek-chat", "medium", protocol="anthropic")
    assert medium.effective == "high"
    assert medium.fields == {"output_config": {"effort": "high"}}


@pytest.mark.parametrize(
    ("model", "level", "expected_effective", "expected_fields", "expected_supported"),
    [
        (
            "openai/gpt-oss-120b",
            "none",
            "low",
            {"reasoning_effort": "low"},
            ("low", "medium", "high"),
        ),
        (
            "openai/gpt-oss-20b",
            "max",
            "high",
            {"reasoning_effort": "high"},
            ("low", "medium", "high"),
        ),
        (
            "qwen/qwen3-32b",
            "none",
            "none",
            {"reasoning_effort": "none"},
            ("none", "low", "medium", "high"),
        ),
        (
            "qwen/qwen3-32b",
            "max",
            "high",
            {"reasoning_effort": "high"},
            ("none", "low", "medium", "high"),
        ),
        (
            "deepseek-r1-distill-llama-70b",
            "none",
            "low",
            {"reasoning_effort": "low"},
            ("low", "medium", "high"),
        ),
        (
            "llama-3.3-70b-versatile",
            "high",
            None,
            {},
            (),
        ),
    ],
)
def test_groq_model_adaptation(
    model: str,
    level: str,
    expected_effective: str | None,
    expected_fields: dict[str, Any],
    expected_supported: tuple[str, ...],
) -> None:
    plan = _plan("groq", model, level)
    assert plan.supported == expected_supported
    assert plan.effective == expected_effective
    assert dict(plan.fields) == expected_fields


@pytest.mark.parametrize(
    ("model", "level", "expected_effective", "expected_fields", "expected_supported"),
    [
        (
            "magistral-medium-latest",
            "none",
            "low",
            {"reasoning_effort": "low"},
            ("low", "medium", "high"),
        ),
        (
            "magistral-medium-latest",
            "max",
            "high",
            {"reasoning_effort": "high"},
            ("low", "medium", "high"),
        ),
        (
            "mistral-large-4",
            "none",
            "low",
            {"reasoning_effort": "low"},
            ("low", "medium", "high"),
        ),
        (
            "mistral-large-latest",
            "high",
            "high",
            {"reasoning_effort": "high"},
            ("low", "medium", "high"),
        ),
        (
            "mistral-small-latest",
            "high",
            None,
            {},
            (),
        ),
    ],
)
def test_mistral_model_adaptation(
    model: str,
    level: str,
    expected_effective: str | None,
    expected_fields: dict[str, Any],
    expected_supported: tuple[str, ...],
) -> None:
    plan = _plan("mistral", model, level)
    assert plan.supported == expected_supported
    assert plan.effective == expected_effective
    assert dict(plan.fields) == expected_fields


@pytest.mark.parametrize(
    ("model", "level", "expected_effective", "expected_fields", "expected_supported"),
    [
        (
            "llama3.1:8b",
            "none",
            "none",
            {"reasoning_effort": "none"},
            ("none", "low", "medium", "high", "max"),
        ),
        (
            "llama3.1:8b",
            "xhigh",
            "max",
            {"reasoning_effort": "max"},
            ("none", "low", "medium", "high", "max"),
        ),
        (
            "gpt-oss:20b",
            "none",
            "low",
            {"reasoning_effort": "low"},
            ("low", "medium", "high"),
        ),
        (
            "gpt-oss:20b",
            "max",
            "high",
            {"reasoning_effort": "high"},
            ("low", "medium", "high"),
        ),
    ],
)
def test_ollama_model_adaptation(
    model: str,
    level: str,
    expected_effective: str | None,
    expected_fields: dict[str, Any],
    expected_supported: tuple[str, ...],
) -> None:
    plan = _plan("ollama", model, level)
    assert plan.supported == expected_supported
    assert plan.effective == expected_effective
    assert dict(plan.fields) == expected_fields


@pytest.mark.parametrize(
    ("model", "level", "expected_effective", "expected_fields", "expected_supported"),
    [
        (
            "openai/gpt-5.2",
            "max",
            "xhigh",
            {"reasoning_effort": "xhigh"},
            ("none", "low", "medium", "high", "xhigh"),
        ),
        (
            "anthropic/claude-opus-4-6",
            "none",
            "low",
            {"reasoning_effort": "low"},
            ("low", "medium", "high", "max"),
        ),
        (
            "anthropic/claude-opus-4-6",
            "xhigh",
            "high",
            {"reasoning_effort": "high"},
            ("low", "medium", "high", "max"),
        ),
        (
            "anthropic/claude-opus-4.6",
            "max",
            "max",
            {"reasoning_effort": "max"},
            ("low", "medium", "high", "max"),
        ),
        (
            "anthropic/claude-opus-5-5",
            "none",
            "low",
            {"reasoning_effort": "low"},
            ("low", "medium", "high", "xhigh", "max"),
        ),
        (
            "google/gemini-2.5-pro",
            "none",
            "low",
            {"reasoning_effort": "low"},
            ("low", "medium", "high"),
        ),
        (
            "deepseek/deepseek-chat",
            "medium",
            "high",
            {"reasoning_effort": "high"},
            ("none", "low", "high", "max"),
        ),
        (
            "mistralai/magistral-medium-latest",
            "none",
            "low",
            {"reasoning_effort": "low"},
            ("low", "medium", "high"),
        ),
        (
            "x-ai/grok-4",
            "max",
            "max",
            {"reasoning_effort": "max"},
            reasoning.CANONICAL_LEVELS,
        ),
        (
            "meta-llama/llama-4",
            "xhigh",
            "xhigh",
            {"reasoning_effort": "xhigh"},
            reasoning.CANONICAL_LEVELS,
        ),
    ],
)
def test_openrouter_upstream_adaptation(
    model: str,
    level: str,
    expected_effective: str | None,
    expected_fields: dict[str, Any],
    expected_supported: tuple[str, ...],
) -> None:
    plan = _plan("openrouter", model, level)
    assert plan.supported == expected_supported
    assert plan.effective == expected_effective
    assert dict(plan.fields) == expected_fields


def test_minimal_alias_and_describe_plan_notes() -> None:
    plan = _plan("openai", "gpt-5.2", "minimal")
    assert plan.requested == "low"
    assert plan.effective == "low"
    assert "minimal" in plan.note
    clamped = _plan("openai", "gpt-5.2", "max")
    assert "max" in clamped.note and "xhigh" in clamped.note
    described = reasoning.describe_plan(clamped)
    assert "requested=max" in described
    assert "effective=xhigh" in described
    assert "reasoning_effort=xhigh" in described
    assert "supported=none, low, medium, high, xhigh" in described
    assert reasoning.wire_label(_plan("openai", "gpt-5.2", None)) == "-"


def _chat_capture(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    provider_name: str,
    provider_cfg: dict[str, Any],
    env_name: str,
    model_id: str,
    reasoning_effort: str,
    extra_body: dict[str, Any] | None = None,
) -> tuple[dict[str, Any], NineRouterClient]:
    monkeypatch.setenv(env_name, _dummy_key(provider_name))
    config = {
        "providers": {provider_name: provider_cfg},
        "models": {
            "default_single_lane_role": "executor",
            "planner": {
                "provider": provider_name,
                "id": model_id,
                "context_limit": 100000,
                "output_limit": 8000,
            },
            "executor": {
                "provider": provider_name,
                "id": model_id,
                "context_limit": 100000,
                "output_limit": 8000,
                "reasoning_effort": reasoning_effort,
            },
        },
        "runtime": {"global_usage_db": None},
    }
    seen: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        seen.append(body)
        if request.url.path.endswith("/messages"):
            return httpx.Response(
                200,
                json={
                    "id": "msg-effort",
                    "type": "message",
                    "role": "assistant",
                    "model": model_id,
                    "content": [{"type": "text", "text": "ok"}],
                    "stop_reason": "end_turn",
                    "usage": {"input_tokens": 10, "output_tokens": 2},
                },
            )
        return httpx.Response(
            200,
            json={
                "id": "chat-effort",
                "model": model_id,
                "choices": [
                    {
                        "message": {"role": "assistant", "content": "ok"},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {"prompt_tokens": 10, "completion_tokens": 2},
            },
        )

    workdir = tmp_path / f"{provider_name}-{model_id.replace('/', '_')}-{reasoning_effort}"
    workdir.mkdir(parents=True, exist_ok=True)
    client = NineRouterClient(
        config,
        usage_db_path=workdir / "usage.db",
        vault=_vault(),
        transport=httpx.MockTransport(handler),
        retry_backoff_sec=0.0,
        max_retries=0,
    )
    asyncio.run(
        client.chat(
            [{"role": "user", "content": "hi"}],
            request_id=f"req-{workdir.name}",
            extra_body=extra_body,
        )
    )
    assert seen, "request was not captured"
    return seen[0], client


@pytest.mark.parametrize(
    ("provider_name", "provider_cfg", "env_name", "model_id", "effort", "expected_key", "expected"),
    [
        (
            "openai",
            {
                "preset": "openai",
                "type": "openai-compatible",
                "base_url": "https://api.openai.com/v1",
                "api_key": "{env:OPENAI_API_KEY}",
            },
            "OPENAI_API_KEY",
            "gpt-5.2",
            "max",
            "reasoning_effort",
            "xhigh",
        ),
        (
            "openai",
            {
                "preset": "openai",
                "type": "openai-compatible",
                "base_url": "https://api.openai.com/v1",
                "api_key": "{env:OPENAI_API_KEY}",
            },
            "OPENAI_API_KEY",
            "gpt-4o",
            "high",
            "reasoning_effort",
            None,
        ),
        (
            "anthropic",
            {
                "preset": "anthropic",
                "type": "anthropic",
                "base_url": "https://api.anthropic.com",
                "api_key": "{env:ANTHROPIC_API_KEY}",
            },
            "ANTHROPIC_API_KEY",
            "claude-opus-4-6",
            "high",
            "output_config",
            {"effort": "high"},
        ),
        (
            "anthropic",
            {
                "preset": "anthropic",
                "type": "anthropic",
                "base_url": "https://api.anthropic.com",
                "api_key": "{env:ANTHROPIC_API_KEY}",
            },
            "ANTHROPIC_API_KEY",
            "claude-opus-4-6",
            "none",
            "thinking",
            {"type": "disabled"},
        ),
        (
            "anthropic",
            {
                "preset": "anthropic",
                "type": "anthropic",
                "base_url": "https://api.anthropic.com",
                "api_key": "{env:ANTHROPIC_API_KEY}",
            },
            "ANTHROPIC_API_KEY",
            "claude-opus-5-5",
            "none",
            "output_config",
            {"effort": "low"},
        ),
        (
            "deepseek",
            {
                "preset": "deepseek",
                "type": "openai-compatible",
                "base_url": "https://api.deepseek.com",
                "api_key": "{env:DEEPSEEK_API_KEY}",
            },
            "DEEPSEEK_API_KEY",
            "deepseek-chat",
            "medium",
            "reasoning_effort",
            "high",
        ),
        (
            "openrouter",
            {
                "preset": "openrouter",
                "type": "openai-compatible",
                "base_url": "https://openrouter.ai/api/v1",
                "api_key": "{env:OPENROUTER_API_KEY}",
            },
            "OPENROUTER_API_KEY",
            "anthropic/claude-opus-4-6",
            "none",
            "reasoning_effort",
            "low",
        ),
        (
            "gemini",
            {
                "preset": "gemini",
                "type": "openai-compatible",
                "base_url": "https://generativelanguage.googleapis.com/v1beta/openai",
                "api_key": "{env:GEMINI_API_KEY}",
            },
            "GEMINI_API_KEY",
            "gemini-3-pro-preview",
            "medium",
            "reasoning_effort",
            "high",
        ),
    ],
)
def test_router_chat_sends_adapted_reasoning_fields(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    provider_name: str,
    provider_cfg: dict[str, Any],
    env_name: str,
    model_id: str,
    effort: str,
    expected_key: str,
    expected: Any,
) -> None:
    body, _client = _chat_capture(
        tmp_path,
        monkeypatch,
        provider_name=provider_name,
        provider_cfg=provider_cfg,
        env_name=env_name,
        model_id=model_id,
        reasoning_effort=effort,
    )
    if expected is None:
        assert expected_key not in body
    else:
        assert body[expected_key] == expected
    if provider_name == "anthropic" and model_id == "claude-opus-4-6" and effort == "high":
        assert body["thinking"] == {"type": "adaptive"}
    if provider_name == "anthropic" and model_id == "claude-opus-4-6" and effort == "none":
        assert "output_config" not in body
    if provider_name == "anthropic" and model_id == "claude-opus-5-5":
        assert "thinking" not in body


def test_router_merges_anthropic_reasoning_with_extra_body_output_config(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    body, client = _chat_capture(
        tmp_path,
        monkeypatch,
        provider_name="anthropic",
        provider_cfg={
            "preset": "anthropic",
            "type": "anthropic",
            "base_url": "https://api.anthropic.com",
            "api_key": "{env:ANTHROPIC_API_KEY}",
        },
        env_name="ANTHROPIC_API_KEY",
        model_id="claude-opus-4-6",
        reasoning_effort="high",
        extra_body={"output_config": {"format": "json"}},
    )
    assert body["output_config"] == {"effort": "high", "format": "json"}
    assert body["thinking"] == {"type": "adaptive"}
    binding = client.default_binding()
    plan = client.reasoning_plan_for_binding(binding)
    assert plan.effective == "high"
    assert reasoning.describe_plan(plan).startswith("requested=high effective=high")


def _make_session(
    tmp_path: Path,
    project: Path,
    config_path: Path,
    config_data: dict[str, Any],
    client: NineRouterClient,
    *,
    session_id: str,
) -> HarnessSession:
    return HarnessSession(
        config=config_data,
        config_path=config_path,
        workspace=project,
        interactive=True,
        client=client,
        vault=_vault(),
        ledger_path=tmp_path / f"ledger-{session_id}.db",
        usage_db_path=tmp_path / f"usage-{session_id}.db",
        session_id=session_id,
        stream=False,
    )


def test_effort_command_persists_jsonc_live_reloads_http_and_rejects_invalid(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", _dummy_key("openai"))
    project = tmp_path / "project"
    project.mkdir()
    config_path = project / "harness.config.jsonc"
    config_path.write_text(
        """{
  // komentar JSONC harus dipertahankan
  "providers": {
    "openai": {
      "preset": "openai",
      "type": "openai-compatible",
      "base_url": "https://api.openai.com/v1",
      "api_key": "{env:OPENAI_API_KEY}"
    }
  },
  "models": {
    "default_single_lane_role": "executor",
    "planner": {
      "provider": "openai",
      "id": "gpt-5.2",
      "context_limit": 100000,
      "output_limit": 8000,
      "reasoning_effort": "high"
    },
    "executor": {
      "provider": "openai",
      "id": "gpt-5.2",
      "context_limit": 100000,
      "output_limit": 8000,
      "reasoning_effort": "low"
    }
  },
  "runtime": {"global_usage_db": null}
}
""",
        encoding="utf-8",
    )
    records: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        records.append(body)
        return httpx.Response(
            200,
            json={
                "id": "chat-cli",
                "model": body.get("model", "gpt-5.2"),
                "choices": [
                    {
                        "message": {"role": "assistant", "content": "ok"},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {"prompt_tokens": 20, "completion_tokens": 2},
            },
        )

    config = load_config(config_path)
    client = NineRouterClient(
        config,
        usage_db_path=tmp_path / "usage-cli.db",
        vault=_vault(),
        transport=httpx.MockTransport(handler),
        retry_backoff_sec=0.0,
        max_retries=0,
    )
    session = _make_session(
        tmp_path,
        project,
        config_path,
        config,
        client,
        session_id="S-effort-cli",
    )
    try:
        shown = session.process_command("/effort")
        assert shown is not None
        assert "Effort lane executor (openai:gpt-5.2)" in shown
        assert "requested : low" in shown
        assert "effective : low" in shown
        assert "wire      : reasoning_effort=low" in shown
        assert "supported :" in shown and "xhigh" in shown

        changed = session.process_command("/effort max")
        assert changed is not None
        assert "diset ke max" in changed
        assert "max tidak didukung" in changed
        assert "effective : xhigh" in changed
        assert "wire      : reasoning_effort=xhigh" in changed
        saved_text = config_path.read_text(encoding="utf-8")
        assert "// komentar JSONC harus dipertahankan" in saved_text
        saved = parse_jsonc(saved_text)
        assert saved["models"]["executor"]["reasoning_effort"] == "max"
        assert saved["models"]["planner"]["reasoning_effort"] == "high"
        assert session.binding.reasoning_effort == "max"
        assert (
            session.client.config["models"]["executor"]["reasoning_effort"] == "max"
        )

        assert "ok" in session.process_message("halo")
        assert len(records) == 1
        assert records[0]["reasoning_effort"] == "xhigh"

        bad = session.process_command("/effort extreme")
        assert bad is not None and "tidak dikenal" in bad
        assert parse_jsonc(config_path.read_text(encoding="utf-8"))["models"][
            "executor"
        ]["reasoning_effort"] == "max"

        bad_format = session.process_command("/effort low high")
        assert bad_format is not None and "Format: /effort" in bad_format

        # Active lane planner: edits only planner role.
        session.process_command("/planner")
        planner_changed = session.process_command("/effort none")
        assert planner_changed is not None
        assert "requested : none" in planner_changed
        saved = parse_jsonc(config_path.read_text(encoding="utf-8"))
        assert saved["models"]["planner"]["reasoning_effort"] == "none"
        assert saved["models"]["executor"]["reasoning_effort"] == "max"

        # Reset to provider default via legacy auto alias.
        reset = session.process_command("/effort auto")
        assert reset is not None
        assert "direset ke default provider" in reset
        saved = parse_jsonc(config_path.read_text(encoding="utf-8"))
        assert saved["models"]["planner"]["reasoning_effort"] == "auto"
    finally:
        session.close()


def test_effort_command_legacy_gateway_mutates_memory_only(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("NINE_ROUTER_API_KEY", _dummy_key("gateway"))
    project = tmp_path / "legacy"
    project.mkdir()
    config_path = project / "harness.config.json"
    config_path.write_text(
        json.dumps(
            {
                "gateway": {
                    "base_url": "http://localhost:20128/v1",
                    "timeout_sec": 120,
                    "request_timeout_sec": 300,
                    "version": "0.6.3",
                },
                "models": {
                    "default_single_lane_role": "executor",
                    "planner": {
                        "id": "planner-model",
                        "context_limit": 100000,
                        "output_limit": 8000,
                        "reasoning_effort": "low",
                    },
                    "executor": {
                        "id": "executor-model",
                        "context_limit": 100000,
                        "output_limit": 8000,
                        "reasoning_effort": "low",
                    },
                },
                "runtime": {"global_usage_db": None},
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    original_text = config_path.read_text(encoding="utf-8")
    records: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        records.append(body)
        return httpx.Response(
            200,
            json={
                "id": "chat-legacy",
                "model": body.get("model", "executor-model"),
                "choices": [
                    {
                        "message": {"role": "assistant", "content": "ok"},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {"prompt_tokens": 10, "completion_tokens": 2},
            },
        )

    config = load_config(config_path)
    client = NineRouterClient(
        config,
        usage_db_path=tmp_path / "usage-legacy.db",
        vault=_vault(),
        transport=httpx.MockTransport(handler),
        retry_backoff_sec=0.0,
        max_retries=0,
    )
    session = _make_session(
        tmp_path,
        project,
        config_path,
        config,
        client,
        session_id="S-effort-legacy",
    )
    try:
        result = session.process_command("/effort high")
        assert result is not None
        assert "berlaku untuk sesi ini" in result
        assert "requested : high" in result
        assert config_path.read_text(encoding="utf-8") == original_text
        assert session.binding.reasoning_effort == "high"
        assert "ok" in session.process_message("halo")
        assert records[0]["reasoning_effort"] == "high"
    finally:
        session.close()


def test_reasoning_persistence_helper_skips_legacy_and_preserves_comments(
    tmp_path: Path,
) -> None:
    from delta_harness import onboarding

    legacy = {
        "gateway": {"base_url": "http://localhost:20128/v1"},
        "models": {
            "planner": {"id": "p", "context_limit": 10, "output_limit": 5},
            "executor": {"id": "e", "context_limit": 10, "output_limit": 5},
        },
    }
    legacy_path = tmp_path / "legacy.json"
    legacy_path.write_text(json.dumps(legacy), encoding="utf-8")
    target, data = onboarding.persist_reasoning_effort(
        config_path=legacy_path,
        config_data=legacy,
        role="executor",
        effort="high",
    )
    assert target is None and data is None
    assert json.loads(legacy_path.read_text(encoding="utf-8")) == legacy

    modern = {
        "providers": {
            "openai": {
                "preset": "openai",
                "type": "openai-compatible",
                "base_url": "https://api.openai.com/v1",
            }
        },
        "models": {
            "planner": {
                "provider": "openai",
                "id": "gpt-5.2",
                "context_limit": 100,
                "output_limit": 50,
                "reasoning_effort": "high",
            },
            "executor": {
                "provider": "openai",
                "id": "gpt-5.2",
                "context_limit": 100,
                "output_limit": 50,
                "reasoning_effort": "low",
            },
        },
    }
    modern_path = tmp_path / "modern.jsonc"
    modern_path.write_text(
        "{\n  // keep\n"
        + json.dumps(modern, indent=2)[2:-2]
        + "\n}\n",
        encoding="utf-8",
    )
    target, data = onboarding.persist_reasoning_effort(
        config_path=modern_path,
        config_data=modern,
        role="executor",
        effort="max",
    )
    assert target is not None and data is not None
    text = modern_path.read_text(encoding="utf-8")
    assert "// keep" in text
    assert parse_jsonc(text)["models"]["executor"]["reasoning_effort"] == "max"
    assert data["models"]["planner"]["reasoning_effort"] == "high"
