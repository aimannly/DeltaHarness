"""HTTP tool-schema validity tests across modes, worker, OpenAI and Anthropic."""

from __future__ import annotations

import asyncio
import copy
import json
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import httpx
import pytest

from delta_harness import modes
from delta_harness.cli import HarnessSession
from delta_harness.compiler.vault import LocalTokenVault
from delta_harness.config import load_config
from delta_harness.router import NineRouterClient, UsageMetrics

CONFIG_PATH = Path(__file__).resolve().parent / "fixtures" / "harness.config.json"

_EXACT_USAGE = UsageMetrics(
    input_tokens=100,
    cached_tokens=0,
    cache_write_tokens=0,
    output_tokens=10,
    usage_status="exact",
    t_miss=100,
)


@dataclass
class _RecordedRequest:
    label: str
    protocol: str
    body: dict[str, Any]


def _protocol_config(protocol: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    cfg = copy.deepcopy(load_config(CONFIG_PATH))
    if protocol == "anthropic":
        monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-" + "A" * 24)
        provider_key = "anthropic"
        providers: dict[str, Any] = {
            "anthropic": {
                "preset": "anthropic",
                "type": "anthropic",
                "base_url": "https://api.anthropic.com",
                "api_key": "{env:ANTHROPIC_API_KEY}",
            }
        }
    else:
        provider_key = "local_openai"
        providers = {
            "local_openai": {
                "type": "openai-compatible",
                "base_url": "http://localhost:9999/v1",
                "api_key": "literal-test-key-1234567890",
            }
        }
    cfg["providers"] = providers
    cfg["models"] = {
        "default_single_lane_role": "executor",
        "planner": {
            "provider": provider_key,
            "id": "planner-model",
            "context_limit": 100000,
            "output_limit": 8000,
        },
        "executor": {
            "provider": provider_key,
            "id": "executor-model",
            "context_limit": 100000,
            "output_limit": 8000,
        },
        "worker_free": ["free-model"],
    }
    cfg["runtime"] = {
        **dict(cfg.get("runtime", {}) or {}),
        "global_usage_db": None,
    }
    return cfg


def _text_response(protocol: str, text: str) -> httpx.Response:
    if protocol == "anthropic":
        return httpx.Response(
            200,
            json={
                "id": "msg-ok",
                "type": "message",
                "role": "assistant",
                "model": "executor-model",
                "content": [{"type": "text", "text": text}],
                "stop_reason": "end_turn",
                "usage": {"input_tokens": 12, "output_tokens": 6},
            },
        )
    return httpx.Response(
        200,
        json={
            "id": "chatcmpl-ok",
            "object": "chat.completion",
            "model": "executor-model",
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": text},
                    "finish_reason": "stop",
                }
            ],
            "usage": {"prompt_tokens": 12, "completion_tokens": 6},
        },
    )


def _tool_call_response(
    protocol: str, name: str, arguments: dict[str, Any]
) -> httpx.Response:
    if protocol == "anthropic":
        return httpx.Response(
            200,
            json={
                "id": "msg-tool",
                "type": "message",
                "role": "assistant",
                "model": "executor-model",
                "content": [
                    {
                        "type": "tool_use",
                        "id": "toolu-1",
                        "name": name,
                        "input": arguments,
                    }
                ],
                "stop_reason": "tool_use",
                "usage": {"input_tokens": 12, "output_tokens": 6},
            },
        )
    return httpx.Response(
        200,
        json={
            "id": "chatcmpl-tool",
            "object": "chat.completion",
            "model": "executor-model",
            "choices": [
                {
                    "index": 0,
                    "message": {
                        "role": "assistant",
                        "content": None,
                        "tool_calls": [
                            {
                                "id": "call-1",
                                "type": "function",
                                "function": {
                                    "name": name,
                                    "arguments": json.dumps(arguments),
                                },
                            }
                        ],
                    },
                    "finish_reason": "tool_calls",
                }
            ],
            "usage": {"prompt_tokens": 12, "completion_tokens": 6},
        },
    )


def _assert_schema_object(schema: Any, *, context: str) -> None:
    assert isinstance(schema, dict), f"{context}: schema must be an object, got {schema!r}"
    assert schema.get("type") == "object", f"{context}: schema type must be object"
    properties = schema.get("properties")
    assert isinstance(properties, dict), f"{context}: properties must be an object"
    for prop_name, prop_schema in properties.items():
        assert isinstance(prop_name, str) and prop_name, (
            f"{context}: invalid property name {prop_name!r}"
        )
        assert isinstance(prop_schema, dict), (
            f"{context}: property {prop_name!r} schema must be an object"
        )
    required = schema.get("required")
    if required is not None:
        assert isinstance(required, list), f"{context}: required must be a list"
        for name in required:
            assert isinstance(name, str) and name in properties, (
                f"{context}: required property {name!r} missing from properties"
            )
    if "additionalProperties" in schema:
        assert isinstance(schema["additionalProperties"], (bool, dict)), (
            f"{context}: additionalProperties must be bool or object"
        )


def _assert_valid_tool_entry(entry: Any, protocol: str, *, context: str) -> None:
    assert isinstance(entry, dict), (
        f"{context}: tool entry must be a schema object, got {type(entry).__name__}: {entry!r}"
    )
    if protocol == "anthropic":
        assert "function" not in entry, f"{context}: Anthropic tool leaked OpenAI shape"
        name = entry.get("name")
        description = entry.get("description")
        input_schema = entry.get("input_schema")
        assert isinstance(name, str) and name.strip(), (
            f"{context}: Anthropic tool missing name"
        )
        assert isinstance(description, str), (
            f"{context}: Anthropic tool {name!r} description must be a string"
        )
        _assert_schema_object(input_schema, context=f"{context}/{name}")
    else:
        assert entry.get("type") == "function", (
            f"{context}: OpenAI tool type must be function"
        )
        function = entry.get("function")
        assert isinstance(function, dict), (
            f"{context}: OpenAI tool function must be an object"
        )
        name = function.get("name")
        description = function.get("description")
        assert isinstance(name, str) and name.strip(), (
            f"{context}: OpenAI tool missing function.name"
        )
        assert isinstance(description, str), (
            f"{context}: OpenAI tool {name!r} function.description must be a string"
        )
        _assert_schema_object(
            function.get("parameters"), context=f"{context}/{name}"
        )


def _tool_names(entries: list[Any], protocol: str) -> list[str]:
    names: list[str] = []
    for entry in entries:
        if not isinstance(entry, dict):
            continue
        if protocol == "anthropic":
            name = entry.get("name")
        else:
            function = entry.get("function")
            name = function.get("name") if isinstance(function, dict) else None
        if isinstance(name, str) and name:
            names.append(name)
    return names


def _make_session(
    tmp_path: Path,
    *,
    name: str,
    protocol: str,
    config: dict[str, Any],
    handler: Any,
    mode: str | None = None,
) -> HarnessSession:
    ws = tmp_path / f"ws-{name}"
    ws.mkdir(parents=True, exist_ok=True)
    config_path = tmp_path / f"{name}.harness.config.json"
    config_path.write_text(json.dumps(config), encoding="utf-8")
    client = NineRouterClient(
        config,
        usage_db_path=tmp_path / f"{name}-usage.db",
        vault=LocalTokenVault(
            include_repo_git_shas=False, include_lockfile_hashes=False
        ),
        transport=httpx.MockTransport(handler),
        retry_backoff_sec=0.0,
        max_retries=0,
        workspace=ws,
        interactive=True,
        confirm_fn=lambda _prompt: True,
    )
    return HarnessSession(
        config=config,
        config_path=config_path,
        workspace=ws,
        interactive=True,
        confirm_fn=lambda _prompt: True,
        client=client,
        ledger_path=tmp_path / f"{name}-ledger.db",
        usage_db_path=tmp_path / f"{name}-usage.db",
        session_id=f"S-tool-{name}",
        mode=mode,
        stream=False,
    )


@pytest.mark.parametrize("protocol", ["openai", "anthropic"])
def test_every_http_request_tools_entries_are_valid_schema_objects(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, protocol: str
) -> None:
    cfg = _protocol_config(protocol, tmp_path, monkeypatch)
    recorded: list[_RecordedRequest] = []

    def record_handler(label: str, responses: list[Any]) -> Any:
        pending = iter(responses)

        def handler(request: httpx.Request) -> httpx.Response:
            body = json.loads(request.content.decode("utf-8"))
            index = sum(1 for item in recorded if item.label.startswith(label))
            recorded.append(
                _RecordedRequest(
                    label=f"{label}#{index + 1}",
                    protocol=protocol,
                    body=body,
                )
            )
            nxt = next(pending)
            if callable(nxt):
                return nxt()
            return nxt

        return handler

    # Coding mode — executor tools.
    session = _make_session(
        tmp_path,
        name=f"{protocol}-coding",
        protocol=protocol,
        config=cfg,
        handler=record_handler("coding", [_text_response(protocol, "ok")]),
    )
    try:
        assert session.process_message("halo") == "ok"
    finally:
        session.close()

    # Coding mode — planner lane tools (/plan).
    session = _make_session(
        tmp_path,
        name=f"{protocol}-planner",
        protocol=protocol,
        config=cfg,
        handler=record_handler(
            "planner", [_text_response(protocol, "1. rencana verifikasi")]
        ),
    )
    try:
        assert session.process_command("/plan") is not None
        response = session.process_message("buat rencana")
        assert "1. rencana verifikasi" in response
    finally:
        session.close()

    # Coding mode — explore subagent (worker) planner tools.
    session = _make_session(
        tmp_path,
        name=f"{protocol}-explore",
        protocol=protocol,
        config=cfg,
        handler=record_handler("explore", [_text_response(protocol, "hasil eksplorasi")]),
    )
    try:
        summary = session.process_command("/explore cari penanda")
        assert summary is not None and "hasil eksplorasi" in summary
    finally:
        session.close()

    # Multi-agent mode — supervisor tools + worker tools (the worker call is #2).
    session = _make_session(
        tmp_path,
        name=f"{protocol}-multi-agent",
        protocol=protocol,
        config=cfg,
        mode="multi-agent",
        handler=record_handler(
            "multi-agent",
            [
                lambda: _tool_call_response(
                    protocol, "spawn_subagent", {"task": "inspect"}
                ),
                _text_response(protocol, "worker done"),
                _text_response(protocol, "done"),
            ],
        ),
    )
    try:
        assert session.process_message("delegasi") == "done"
    finally:
        session.close()

    # All mode schemas directly validate as OpenAI schema objects.
    for mode_name in modes.MODE_NAMES:
        schemas = modes.mode_tool_schemas(mode_name)
        assert schemas, f"mode {mode_name} has no tool schemas"
        for index, entry in enumerate(schemas):
            _assert_valid_tool_entry(
                entry,
                "openai",
                context=f"mode-schema/{mode_name}[{index}]",
            )

    # Workflow schemas sent through the real router in both wire formats
    # (workflow mode itself stays fail-closed and cannot open a session).
    workflow_ws = tmp_path / f"ws-{protocol}-workflow"
    workflow_ws.mkdir(parents=True, exist_ok=True)
    workflow_client = NineRouterClient(
        cfg,
        usage_db_path=tmp_path / f"{protocol}-workflow-usage.db",
        vault=LocalTokenVault(
            include_repo_git_shas=False, include_lockfile_hashes=False
        ),
        transport=httpx.MockTransport(
            record_handler(
                "workflow", [_text_response(protocol, "workflow ok")]
            )
        ),
        retry_backoff_sec=0.0,
        max_retries=0,
        workspace=workflow_ws,
        interactive=True,
        confirm_fn=lambda _prompt: True,
    )
    result = asyncio.run(
        workflow_client.chat(
            messages=[{"role": "user", "content": "workflow step"}],
            role="executor",
            tools=modes.mode_tool_schemas("workflow"),
            stream=False,
        )
    )
    assert result.content == "workflow ok"

    assert recorded, "expected at least one HTTP request"
    worker_request = next(
        (
            item
            for item in recorded
            if item.label.startswith("multi-agent#2")
        ),
        None,
    )
    assert worker_request is not None, "worker HTTP request was not captured"
    assert worker_request.body.get("tools"), "worker request must include tools"

    for item in recorded:
        if "tools" not in item.body:
            continue
        tools = item.body["tools"]
        assert isinstance(tools, list) and tools, (
            f"{item.label}: tools must be a non-empty list"
        )
        for index, entry in enumerate(tools):
            _assert_valid_tool_entry(
                entry,
                item.protocol,
                context=f"{item.label}/tools[{index}]",
            )
        names = _tool_names(tools, item.protocol)
        assert len(names) == len(tools), (
            f"{item.label}: every tool entry must expose a name"
        )
        assert len(set(names)) == len(names), (
            f"{item.label}: duplicate tool names in request: {names}"
        )

    worker_tools = worker_request.body["tools"]
    worker_names = _tool_names(worker_tools, worker_request.protocol)
    assert "blackboard_read" in worker_names, (
        f"worker tools missing blackboard_read: {worker_names}"
    )
    assert "blackboard_write" in worker_names, (
        f"worker tools missing blackboard_write: {worker_names}"
    )
