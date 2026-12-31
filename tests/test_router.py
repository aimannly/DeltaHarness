"""Tests for the async 9Router adapter and usage telemetry (FR-01, FR-05)."""

from __future__ import annotations

import asyncio
import json
import os
import sqlite3
import time
from datetime import date
from pathlib import Path
from typing import Any

import httpx
import pytest

from delta_harness.compiler.vault import LocalTokenVault
from delta_harness.config import load_config
from delta_harness.ledger import db
from delta_harness.procenv import clean_env
from delta_harness.router import (
    API_KEY_ENV,
    NineRouterClient,
    RouterAttemptEvent,
    RouterError,
    RouterHTTPError,
    RouterTimeoutError,
    RouterTransportError,
    api_key_issue,
    normalize_usage,
    resolve_model_binding,
)

CONFIG_PATH = Path(__file__).resolve().parent / "fixtures" / "harness.config.json"
GHP = "ghp_" + "A1b2C3d4E5f6G7h8I9j0K1l2M3n4O5p6Q7r8"


def make_config() -> dict[str, Any]:
    return load_config(CONFIG_PATH)


def make_vault() -> LocalTokenVault:
    return LocalTokenVault(
        include_repo_git_shas=False, include_lockfile_hashes=False
    )


def usage_rows(db_path: Path) -> list[sqlite3.Row]:
    conn = db.connect(db_path)
    try:
        return conn.execute(
            "SELECT * FROM llm_usage_events ORDER BY request_id"
        ).fetchall()
    finally:
        conn.close()


def json_response(payload: dict[str, Any], status: int = 200) -> httpx.Response:
    return httpx.Response(status, json=payload)


def sse_response(events: list[dict[str, Any] | str]) -> httpx.Response:
    chunks: list[str] = []
    for event in events:
        if isinstance(event, str):
            chunks.append(f"data: {event}\n\n")
        else:
            chunks.append(f"data: {json.dumps(event)}\n\n")
    body = "".join(chunks).encode("utf-8")
    return httpx.Response(
        200, content=body, headers={"content-type": "text/event-stream"}
    )


def make_client(
    tmp_path: Path,
    handler,
    **kwargs: Any,
) -> tuple[NineRouterClient, Path]:
    db_path = tmp_path / "global_usage.db"
    client = NineRouterClient(
        make_config(),
        usage_db_path=db_path,
        vault=make_vault(),
        transport=httpx.MockTransport(handler),
        retry_backoff_sec=0.0,
        **kwargs,
    )
    return client, db_path


# --- Role mapping & usage normalization -------------------------------------


def test_role_mapping_and_default_executor() -> None:
    config = make_config()
    default = resolve_model_binding(config, "executor")
    assert default.model_id == "kenari/test-executor"
    assert default.provider == "kenari"
    assert default.context_limit == 120000
    assert default.output_limit == 16000
    assert default.fallback_model == "kenari/deepseek-v4-1-flash-1214"

    planner = resolve_model_binding(config, "planner")
    assert planner.model_id == "kenari/deepseek-v4-1-flash-1214"
    assert planner.agent_tier == "planner"

    worker = resolve_model_binding(config, "worker_free")
    assert worker.model_id == "deepseek-v4.1-flash-free"
    assert worker.agent_tier == "worker_free"

    fallback = resolve_model_binding(config, "fallback")
    assert fallback.model_id == "kenari/deepseek-v4-1-flash-1214"
    assert fallback.agent_tier == "fallback"

    client = NineRouterClient(config, usage_db_path=None)
    assert client.default_binding().model_id == "kenari/test-executor"


@pytest.mark.parametrize(
    ("usage", "expected_cached", "expected_write", "expected_reasoning"),
    [
        (
            {
                "prompt_tokens": 5000,
                "completion_tokens": 100,
                "prompt_tokens_details": {"cached_tokens": 1200},
                "completion_tokens_details": {"reasoning_tokens": 40},
            },
            1200,
            None,
            40,
        ),
        (
            {
                "prompt_tokens": 5000,
                "completion_tokens": 100,
                "prompt_cache_hit_tokens": 900,
                "reasoning_tokens": 12,
            },
            900,
            None,
            12,
        ),
        (
            {
                "input_tokens": 5000,
                "output_tokens": 100,
                "cache_read_input_tokens": 700,
                "cache_creation_input_tokens": 300,
            },
            700,
            300,
            None,
        ),
    ],
)
def test_normalize_usage_cross_provider_cache_formats(
    usage: dict[str, Any],
    expected_cached: int | None,
    expected_write: int | None,
    expected_reasoning: int | None,
) -> None:
    metrics = normalize_usage(usage, buffer_tokens=2000, gateway_version="0.6.3")
    assert metrics.usage_status == "exact"
    assert metrics.raw_input_tokens == 5000
    assert metrics.gateway_buffer_applied == 2000
    assert metrics.input_tokens == 3000
    assert metrics.cached_tokens == expected_cached
    assert metrics.cache_write_tokens == expected_write
    assert metrics.reasoning_tokens == expected_reasoning
    assert metrics.output_tokens == 100
    assert metrics.t_miss == 3000 - (expected_cached or 0) - (expected_write or 0)
    assert metrics.cost_usd_est is None


def test_buffer_correction_2000_and_non_negative_clamp() -> None:
    normal = normalize_usage({"prompt_tokens": 12000, "completion_tokens": 500})
    assert normal.raw_input_tokens == 12000
    assert normal.gateway_buffer_applied == 2000
    assert normal.input_tokens == 10000
    assert normal.buffer_clamped is False

    small = normalize_usage({"prompt_tokens": 1200, "completion_tokens": 50})
    assert small.raw_input_tokens == 1200
    assert small.gateway_buffer_applied == 1200
    assert small.input_tokens == 0
    assert small.buffer_clamped is True
    assert small.t_miss == 0

    zero = normalize_usage({"prompt_tokens": 0, "completion_tokens": 5})
    assert zero.input_tokens == 0
    assert zero.gateway_buffer_applied == 0
    assert zero.buffer_clamped is False

    assert normalize_usage(None).usage_status == "unknown"
    assert normalize_usage({}).usage_status == "unknown"
    assert normalize_usage({"prompt_tokens": 5000}).usage_status == "unknown"
    assert normalize_usage({"prompt_tokens": 5000}).input_tokens is None


# --- Non-streaming / streaming ----------------------------------------------


def test_non_streaming_cache_hit_records_usage(tmp_path: Path) -> None:
    seen: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(json.loads(request.content.decode("utf-8")))
        return json_response(
            {
                "id": "chatcmpl-1",
                "model": "kenari/test-executor",
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": "hello"},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {
                    "prompt_tokens": 12000,
                    "completion_tokens": 500,
                    "total_tokens": 12500,
                    "prompt_tokens_details": {"cached_tokens": 4000},
                    "completion_tokens_details": {"reasoning_tokens": 75},
                },
            }
        )

    client, db_path = make_client(tmp_path, handler)
    result = asyncio.run(
        client.chat(
            [{"role": "user", "content": "hi"}],
            request_id="req-cache-hit",
        )
    )
    assert result.content == "hello"
    assert result.finish_reason == "stop"
    assert result.usage.raw_input_tokens == 12000
    assert result.usage.gateway_buffer_applied == 2000
    assert result.usage.gateway_version == "0.6.3"
    assert result.usage.input_tokens == 10000
    assert result.usage.cached_tokens == 4000
    assert result.usage.output_tokens == 500
    assert result.usage.reasoning_tokens == 75
    assert result.usage.t_miss == 6000
    assert result.usage.cost_usd_est is None
    assert result.usage.usage_status == "exact"
    assert seen[0]["model"] == "kenari/test-executor"
    assert seen[0]["stream"] is False
    assert "stream_options" not in seen[0]

    rows = usage_rows(db_path)
    assert len(rows) == 1
    row = rows[0]
    assert row["request_id"] == "req-cache-hit"
    assert row["source"] == "delta_harness"
    assert row["agent_tier"] == "executor"
    assert row["provider"] == "kenari"
    assert row["model_id"] == "kenari/test-executor"
    assert row["raw_input_tokens"] == 12000
    assert row["gateway_buffer_applied"] == 2000
    assert row["gateway_version"] == "0.6.3"
    assert row["input_tokens"] == 10000
    assert row["cached_tokens"] == 4000
    assert row["output_tokens"] == 500
    assert row["reasoning_tokens"] == 75
    assert row["usage_status"] == "exact"
    assert row["cost_usd_est"] is None


def test_worker_free_tier_handles_cached_tokens_normalization_and_usage_report(
    tmp_path: Path,
) -> None:
    from delta_harness.ledger import db
    from delta_harness.usage import build_usage_report, format_usage_csv

    seen: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(json.loads(request.content.decode("utf-8")))
        return json_response(
            {
                "id": "chatcmpl-worker-free",
                "model": "deepseek-v4.1-flash-free",
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": "worker ok"},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {
                    "prompt_tokens": 5000,
                    "completion_tokens": 120,
                    "total_tokens": 5120,
                    "prompt_tokens_details": {"cached_tokens": 1800},
                },
            }
        )

    client, db_path = make_client(tmp_path, handler)
    result = asyncio.run(
        client.chat(
            [{"role": "user", "content": "do worker task"}],
            role="worker_free",
            request_id="req-worker-free",
            session_id="S-worker-free",
        )
    )
    assert result.content == "worker ok"
    # Fixture gateway applies the 2000-token gateway buffer; cached tokens pass
    # through and clamp to the corrected input.
    assert result.usage.raw_input_tokens == 5000
    assert result.usage.gateway_buffer_applied == 2000
    assert result.usage.input_tokens == 3000
    assert result.usage.cached_tokens == 1800
    assert result.usage.output_tokens == 120
    assert result.usage.t_miss == 1200
    assert result.usage.usage_status == "exact"
    assert seen[0]["model"] == "deepseek-v4.1-flash-free"

    rows = usage_rows(db_path)
    assert len(rows) == 1
    row = rows[0]
    assert row["agent_tier"] == "worker_free"
    assert row["provider"] == "9router"
    assert row["input_tokens"] == 3000
    assert row["cached_tokens"] == 1800
    assert row["output_tokens"] == 120

    conn = db.connect(db_path)
    try:
        report = build_usage_report(
            conn, days=1, today=date.today(), config=make_config()
        )
    finally:
        conn.close()
    worker_rows = [item for item in report.rows if item.agent_tier == "worker_free"]
    assert worker_rows
    assert worker_rows[0].requests == 1
    assert worker_rows[0].input_tokens == 3000
    assert worker_rows[0].cached_tokens == 1800
    assert worker_rows[0].output_tokens == 120
    csv_text = format_usage_csv(report)
    assert "worker_free" in csv_text
    assert ",1800," in csv_text


def test_streaming_with_usage(tmp_path: Path) -> None:
    seen: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(json.loads(request.content.decode("utf-8")))
        return sse_response(
            [
                {"id": "chatcmpl-s", "model": "kenari/test-executor",
                 "choices": [{"index": 0, "delta": {"content": "Hel"}}]},
                {"id": "chatcmpl-s", "model": "kenari/test-executor",
                 "choices": [{"index": 0, "delta": {"content": "lo"}, "finish_reason": "stop"}]},
                {
                    "id": "chatcmpl-s",
                    "model": "kenari/test-executor",
                    "choices": [],
                    "usage": {
                        "prompt_tokens": 7000,
                        "completion_tokens": 250,
                        "prompt_tokens_details": {"cached_tokens": 2000},
                    },
                },
                "[DONE]",
            ]
        )

    client, db_path = make_client(tmp_path, handler)
    result = asyncio.run(
        client.chat(
            [{"role": "user", "content": "stream please"}],
            stream=True,
            request_id="req-stream-usage",
        )
    )
    assert result.content == "Hello"
    assert result.finish_reason == "stop"
    assert seen[0]["stream"] is True
    assert seen[0]["stream_options"] == {"include_usage": True}
    assert result.usage.usage_status == "exact"
    assert result.usage.raw_input_tokens == 7000
    assert result.usage.gateway_buffer_applied == 2000
    assert result.usage.input_tokens == 5000
    assert result.usage.cached_tokens == 2000
    assert result.usage.output_tokens == 250
    assert result.usage.t_miss == 3000
    assert result.usage.cost_usd_est is None

    rows = usage_rows(db_path)
    assert len(rows) == 1
    assert rows[0]["input_tokens"] == 5000
    assert rows[0]["cached_tokens"] == 2000
    assert rows[0]["usage_status"] == "exact"


def test_streaming_without_usage_is_unknown_not_zero(tmp_path: Path) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return sse_response(
            [
                {"id": "chatcmpl-n", "model": "kenari/test-executor",
                 "choices": [{"index": 0, "delta": {"content": "partial"}}]},
                {"id": "chatcmpl-n", "model": "kenari/test-executor",
                 "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]},
                "[DONE]",
            ]
        )

    client, db_path = make_client(tmp_path, handler)
    result = asyncio.run(
        client.chat(
            [{"role": "user", "content": "no usage"}],
            stream=True,
            request_id="req-stream-unknown",
        )
    )
    assert result.content == "partial"
    assert result.usage.usage_status == "unknown"
    assert result.usage.raw_input_tokens is None
    assert result.usage.input_tokens is None
    assert result.usage.cached_tokens is None
    assert result.usage.output_tokens is None
    assert result.usage.t_miss is None
    assert result.usage.cost_usd_est is None

    rows = usage_rows(db_path)
    assert len(rows) == 1
    row = rows[0]
    assert row["usage_status"] == "unknown"
    assert row["input_tokens"] is None
    assert row["raw_input_tokens"] is None
    assert row["output_tokens"] is None
    assert row["cached_tokens"] is None
    assert row["gateway_buffer_applied"] == 0
    assert row["cost_usd_est"] is None


def test_streaming_with_partial_usage_is_unknown(tmp_path: Path) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return sse_response(
            [
                {"id": "chatcmpl-p", "choices": [{"index": 0, "delta": {"content": "x"}}]},
                {"id": "chatcmpl-p", "choices": [], "usage": {"prompt_tokens": 5000}},
                "[DONE]",
            ]
        )

    client, db_path = make_client(tmp_path, handler)
    result = asyncio.run(
        client.chat(
            [{"role": "user", "content": "partial"}],
            stream=True,
            request_id="req-stream-partial",
        )
    )
    assert result.usage.usage_status == "unknown"
    assert result.usage.input_tokens is None
    assert result.usage.output_tokens is None
    rows = usage_rows(db_path)
    assert len(rows) == 1
    assert rows[0]["usage_status"] == "unknown"
    assert rows[0]["input_tokens"] is None


def test_streaming_tool_calls_are_accumulated(tmp_path: Path) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return sse_response(
            [
                {"id": "c1", "choices": [{"index": 0, "delta": {"tool_calls": [
                    {"index": 0, "id": "call_1", "type": "function",
                     "function": {"name": "inspect_", "arguments": "{\"receipt"}}
                ]}}]},
                {"id": "c1", "choices": [{"index": 0, "delta": {"tool_calls": [
                    {"index": 0, "function": {"name": "receipt", "arguments": "_id\":\"RCPT-01\"}"}}
                ]}, "finish_reason": "tool_calls"}]},
                {"id": "c1", "choices": [], "usage": {"prompt_tokens": 3000, "completion_tokens": 20}},
                "[DONE]",
            ]
        )

    client, _ = make_client(tmp_path, handler)
    result = asyncio.run(
        client.chat([{"role": "user", "content": "use tool"}], stream=True,
                    request_id="req-tools")
    )
    assert result.tool_calls is not None
    assert result.tool_calls[0]["id"] == "call_1"
    assert result.tool_calls[0]["function"]["name"] == "inspect_receipt"
    assert json.loads(result.tool_calls[0]["function"]["arguments"]) == {
        "receipt_id": "RCPT-01"
    }


def test_streaming_on_delta_emits_chunks_with_tools_and_usage(tmp_path: Path) -> None:
    seen: list[dict[str, Any]] = []
    deltas: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(json.loads(request.content.decode("utf-8")))
        return sse_response(
            [
                {"id": "c-delta", "model": "kenari/test-executor",
                 "choices": [{"index": 0, "delta": {"content": "Let me "}}]},
                {"id": "c-delta", "choices": [{"index": 0, "delta": {"tool_calls": [
                    {"index": 0, "id": "call_d", "type": "function",
                     "function": {"name": "inspect_", "arguments": "{\"receipt"}}
                ]}}]},
                {"id": "c-delta", "choices": [{"index": 0, "delta": {"content": "check."}}]},
                {"id": "c-delta", "choices": [{"index": 0, "delta": {"tool_calls": [
                    {"index": 0, "function": {"name": "receipt", "arguments": "_id\":\"RCPT-02\"}"}}
                ]}, "finish_reason": "tool_calls"}]},
                {"id": "c-delta", "choices": [], "usage": {
                    "prompt_tokens": 5000, "completion_tokens": 40,
                    "prompt_tokens_details": {"cached_tokens": 1000},
                }},
                "[DONE]",
            ]
        )

    client, db_path = make_client(tmp_path, handler)
    result = asyncio.run(
        client.chat(
            [{"role": "user", "content": "use tool"}],
            stream=True,
            on_delta=deltas.append,
            request_id="req-delta",
        )
    )
    assert seen[0]["stream"] is True
    assert seen[0]["stream_options"] == {"include_usage": True}
    assert deltas == ["Let me ", "check."]
    assert result.content == "Let me check."
    assert result.tool_calls is not None
    assert result.tool_calls[0]["id"] == "call_d"
    assert result.tool_calls[0]["function"]["name"] == "inspect_receipt"
    assert json.loads(result.tool_calls[0]["function"]["arguments"]) == {
        "receipt_id": "RCPT-02"
    }
    assert result.finish_reason == "tool_calls"
    assert result.usage.usage_status == "exact"
    assert result.usage.input_tokens == 3000
    assert result.usage.cached_tokens == 1000
    assert result.usage.output_tokens == 40
    rows = usage_rows(db_path)
    assert len(rows) == 1
    assert rows[0]["request_id"] == "req-delta"
    assert rows[0]["cached_tokens"] == 1000


def test_on_delta_enables_streaming_with_async_callback(tmp_path: Path) -> None:
    seen: list[dict[str, Any]] = []
    deltas: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(json.loads(request.content.decode("utf-8")))
        return sse_response(
            [
                {"id": "c-async", "choices": [{"index": 0, "delta": {"content": "a"}}]},
                {"id": "c-async", "choices": [{"index": 0, "delta": {"content": "b"},
                 "finish_reason": "stop"}]},
                "[DONE]",
            ]
        )

    async def collect(piece: str) -> None:
        deltas.append(piece)

    client, _ = make_client(tmp_path, handler)
    result = asyncio.run(
        client.chat(
            [{"role": "user", "content": "hi"}],
            on_delta=collect,
            request_id="req-delta-async",
        )
    )
    assert seen[0]["stream"] is True
    assert deltas == ["a", "b"]
    assert result.content == "ab"


def test_body_uses_binding_output_limit_and_reasoning_effort(tmp_path: Path) -> None:
    seen: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(json.loads(request.content.decode("utf-8")))
        return json_response(
            {
                "id": "limits-1",
                "model": "kenari/test-executor",
                "choices": [
                    {
                        "message": {"role": "assistant", "content": "ok"},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {"prompt_tokens": 4000, "completion_tokens": 10},
            }
        )

    client, _ = make_client(tmp_path, handler)
    asyncio.run(
        client.chat(
            [{"role": "user", "content": "defaults"}],
            request_id="req-bind-defaults",
        )
    )
    assert seen[0]["max_tokens"] == 16000
    assert seen[0]["reasoning_effort"] == "low"

    asyncio.run(
        client.chat(
            [{"role": "user", "content": "override"}],
            request_id="req-bind-override",
            max_tokens=777,
            reasoning_effort="high",
        )
    )
    assert seen[1]["max_tokens"] == 777
    assert seen[1]["reasoning_effort"] == "high"


def test_fallback_body_uses_fallback_binding_limits(tmp_path: Path) -> None:
    config = make_config()
    config["models"]["planner"]["output_limit"] = 3210
    config["models"]["planner"]["reasoning_effort"] = "high"
    seen: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        seen.append(body)
        if body["model"] == "kenari/deepseek-v4-1-flash-1214":
            return httpx.Response(400, json={"error": "primary down"})
        return json_response(
            {
                "id": "limits-fb",
                "model": "kenari/glm-5-3-flash",
                "choices": [
                    {
                        "message": {"role": "assistant", "content": "fallback ok"},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {"prompt_tokens": 4000, "completion_tokens": 10},
            }
        )

    db_path = tmp_path / "global_usage.db"
    client = NineRouterClient(
        config,
        usage_db_path=db_path,
        vault=make_vault(),
        transport=httpx.MockTransport(handler),
        retry_backoff_sec=0.0,
    )
    result = asyncio.run(
        client.chat(
            [{"role": "user", "content": "planner fallback"}],
            role="planner",
            request_id="req-bind-fallback",
        )
    )
    assert result.fallback_used is True
    assert [body["model"] for body in seen] == [
        "kenari/deepseek-v4-1-flash-1214",
        "kenari/glm-5-3-flash",
    ]
    assert seen[0]["max_tokens"] == 3210
    assert seen[0]["reasoning_effort"] == "high"
    assert seen[1]["max_tokens"] == 16000
    assert seen[1]["reasoning_effort"] == "low"


# --- Retry / fallback / error telemetry -------------------------------------


def test_retry_records_exactly_one_row_per_request_id(tmp_path: Path) -> None:
    calls = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        if calls["n"] == 1:
            return httpx.Response(503, json={"error": "busy"})
        return json_response(
            {
                "id": "ok-1",
                "model": "kenari/test-executor",
                "choices": [{"message": {"role": "assistant", "content": "ok"},
                             "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 6000, "completion_tokens": 100},
            }
        )

    client, db_path = make_client(tmp_path, handler, max_retries=2)
    result = asyncio.run(
        client.chat([{"role": "user", "content": "retry me"}], request_id="req-retry")
    )
    assert calls["n"] == 2
    assert result.attempts == 2
    assert result.content == "ok"
    rows = usage_rows(db_path)
    assert len(rows) == 1
    assert rows[0]["request_id"] == "req-retry"
    assert rows[0]["usage_status"] == "exact"
    assert rows[0]["input_tokens"] == 4000
    assert rows[0]["agent_tier"] == "executor"
    assert rows[0]["attempts"] == 2
    failed = json.loads(rows[0]["failed_attempts_json"])
    assert len(failed) == 1
    assert failed[0]["attempt"] == 1
    assert failed[0]["model"] == "kenari/test-executor"
    assert "503" in failed[0]["reason"]


def test_retry_records_tier0_and_rehydration_metrics_once(
    tmp_path: Path,
) -> None:
    calls = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        if calls["n"] == 1:
            return httpx.Response(503, json={"error": "busy"})
        return json_response(
            {
                "id": "metrics-1",
                "model": "kenari/test-executor",
                "choices": [
                    {
                        "message": {"role": "assistant", "content": "ok"},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {"prompt_tokens": 5000, "completion_tokens": 100},
            }
        )

    client, db_path = make_client(tmp_path, handler, max_retries=2)
    asyncio.run(
        client.chat(
            [{"role": "user", "content": "metrics"}],
            request_id="req-metrics",
            tier0_saved_tokens_est=1250,
            rehydration_count=2,
        )
    )
    rows = usage_rows(db_path)
    assert len(rows) == 1
    assert rows[0]["tier0_saved_tokens_est"] == 1250
    assert rows[0]["rehydration_count"] == 2


def test_fallback_records_one_row_with_fallback_tier(tmp_path: Path) -> None:
    models_seen: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        models_seen.append(body["model"])
        if body["model"] == "kenari/test-executor":
            return httpx.Response(400, json={"error": "primary down"})
        return json_response(
            {
                "id": "fb-1",
                "model": "kenari/deepseek-v4-1-flash-1214",
                "choices": [{"message": {"role": "assistant", "content": "from fallback"},
                             "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 9000, "completion_tokens": 200},
            }
        )

    client, db_path = make_client(tmp_path, handler, max_retries=1)
    result = asyncio.run(
        client.chat([{"role": "user", "content": "fallback"}], request_id="req-fallback")
    )
    assert models_seen == ["kenari/test-executor", "kenari/deepseek-v4-1-flash-1214"]
    assert result.fallback_used is True
    assert result.model_id == "kenari/deepseek-v4-1-flash-1214"
    assert result.agent_tier == "fallback"
    rows = usage_rows(db_path)
    assert len(rows) == 1
    row = rows[0]
    assert row["request_id"] == "req-fallback"
    assert row["agent_tier"] == "fallback"
    assert row["model_id"] == "kenari/deepseek-v4-1-flash-1214"
    assert row["usage_status"] == "exact"
    assert row["input_tokens"] == 7000
    assert row["cost_usd_est"] is None
    assert row["attempts"] == 2
    failed = json.loads(row["failed_attempts_json"])
    assert failed == [
        {
            "attempt": 1,
            "model": "kenari/test-executor",
            "reason": "HTTP 400",
        }
    ]


def test_retry_and_fallback_events_include_attempt_model_and_reason(
    tmp_path: Path,
) -> None:
    models_seen: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        models_seen.append(body["model"])
        if body["model"] == "kenari/test-executor":
            return httpx.Response(503, json={"error": "busy"})
        return json_response(
            {
                "id": "events-1",
                "model": "kenari/deepseek-v4-1-flash-1214",
                "choices": [
                    {
                        "message": {"role": "assistant", "content": "ok"},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {"prompt_tokens": 5000, "completion_tokens": 50},
            }
        )

    events: list[RouterAttemptEvent] = []
    client, db_path = make_client(
        tmp_path, handler, max_retries=1, on_attempt_event=events.append
    )
    result = asyncio.run(
        client.chat([{"role": "user", "content": "events"}], request_id="req-events")
    )
    assert result.attempts == 3
    assert result.fallback_used is True
    assert models_seen == [
        "kenari/test-executor",
        "kenari/test-executor",
        "kenari/deepseek-v4-1-flash-1214",
    ]
    assert [(event.kind, event.attempt, event.model_id) for event in events] == [
        ("retry", 2, "kenari/test-executor"),
        ("fallback", 3, "kenari/deepseek-v4-1-flash-1214"),
    ]
    assert all("503" in event.reason for event in events)
    rows = usage_rows(db_path)
    assert len(rows) == 1
    row = rows[0]
    assert row["attempts"] == 3
    failed = json.loads(row["failed_attempts_json"])
    assert [item["attempt"] for item in failed] == [1, 2]
    assert [item["model"] for item in failed] == [
        "kenari/test-executor",
        "kenari/test-executor",
    ]
    assert all("503" in item["reason"] for item in failed)


def test_retry_and_fallback_event_reasons_omit_error_body(tmp_path: Path) -> None:
    marker = "marker-7f3a9c"
    calls = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        if calls["n"] == 1:
            return httpx.Response(503, json={"error": marker, "detail": marker})
        return json_response(
            {
                "id": "reason-1",
                "model": "kenari/test-executor",
                "choices": [
                    {
                        "message": {"role": "assistant", "content": "ok"},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {"prompt_tokens": 5000, "completion_tokens": 50},
            }
        )

    events: list[RouterAttemptEvent] = []
    client, db_path = make_client(
        tmp_path, handler, max_retries=1, on_attempt_event=events.append
    )
    result = asyncio.run(
        client.chat(
            [{"role": "user", "content": "reason"}],
            request_id="req-reason-retry",
        )
    )
    assert result.attempts == 2
    assert [event.reason for event in events] == ["HTTP 503"]
    assert all(marker not in event.reason for event in events)
    rows = usage_rows(db_path)
    assert len(rows) == 1
    failed = json.loads(rows[0]["failed_attempts_json"])
    assert failed == [
        {
            "attempt": 1,
            "model": "kenari/test-executor",
            "reason": "HTTP 503",
        }
    ]
    assert marker not in rows[0]["failed_attempts_json"]
    assert marker not in json.dumps([dict(row) for row in rows], ensure_ascii=False)


def test_transport_failure_reason_is_error_class_without_message(
    tmp_path: Path,
) -> None:
    marker = "marker-transport-7f3a"

    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError(marker)

    client, db_path = make_client(tmp_path, handler, max_retries=0)
    with pytest.raises(Exception):
        asyncio.run(
            client.chat(
                [{"role": "user", "content": "offline"}],
                request_id="req-reason-transport",
                allow_fallback=False,
            )
        )
    rows = usage_rows(db_path)
    assert len(rows) == 1
    failed = json.loads(rows[0]["failed_attempts_json"])
    assert failed == [
        {
            "attempt": 1,
            "model": "kenari/test-executor",
            "reason": "RouterTransportError",
        }
    ]
    assert marker not in rows[0]["failed_attempts_json"]


def test_total_failure_records_one_failed_row(tmp_path: Path) -> None:
    calls = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        return httpx.Response(500, json={"error": "boom"})

    client, db_path = make_client(tmp_path, handler, max_retries=1)
    with pytest.raises(RouterHTTPError):
        asyncio.run(
            client.chat(
                [{"role": "user", "content": "fail"}],
                request_id="req-fail",
                allow_fallback=False,
            )
        )
    assert calls["n"] == 2
    rows = usage_rows(db_path)
    assert len(rows) == 1
    row = rows[0]
    assert row["request_id"] == "req-fail"
    assert row["usage_status"] == "failed"
    assert row["input_tokens"] is None
    assert row["raw_input_tokens"] is None
    assert row["output_tokens"] is None
    assert row["cost_usd_est"] is None
    assert row["attempts"] == 2
    failed = json.loads(row["failed_attempts_json"])
    assert [item["attempt"] for item in failed] == [1, 2]
    assert all("500" in item["reason"] for item in failed)


def test_transport_error_records_failed_row(tmp_path: Path) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("connection refused")

    client, db_path = make_client(tmp_path, handler, max_retries=0)
    with pytest.raises(Exception) as excinfo:
        asyncio.run(
            client.chat(
                [{"role": "user", "content": "offline"}],
                request_id="req-offline",
                allow_fallback=False,
            )
        )
    assert "9Router" in str(excinfo.value)
    rows = usage_rows(db_path)
    assert len(rows) == 1
    assert rows[0]["usage_status"] == "failed"


def test_reusing_request_id_does_not_duplicate_row(tmp_path: Path) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return json_response(
            {
                "id": "dup-1",
                "model": "kenari/test-executor",
                "choices": [{"message": {"role": "assistant", "content": "x"},
                             "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 4000, "completion_tokens": 10},
            }
        )

    client, db_path = make_client(tmp_path, handler)
    for _ in range(2):
        asyncio.run(
            client.chat([{"role": "user", "content": "same"}], request_id="req-same")
        )
    rows = usage_rows(db_path)
    assert len(rows) == 1


# --- Total per-request timeout ----------------------------------------------


class _SlowSSEStream(httpx.AsyncByteStream):
    async def __aiter__(self):
        yield (
            b'data: {"id":"slow","choices":[{"index":0,'
            b'"delta":{"content":"partial"}}]}\n\n'
        )
        await asyncio.sleep(2.0)
        yield b"data: [DONE]\n\n"

    async def aclose(self) -> None:
        return None


def test_total_request_timeout_non_streaming(tmp_path: Path) -> None:
    calls = {"n": 0}
    config = make_config()
    config["gateway"].pop("request_timeout_sec", None)
    config["gateway"]["total_timeout_sec"] = 0.05

    async def handler(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        await asyncio.sleep(2.0)
        return json_response({"choices": []})

    db_path = tmp_path / "global_usage.db"
    client = NineRouterClient(
        config,
        usage_db_path=db_path,
        vault=make_vault(),
        transport=httpx.MockTransport(handler),
        retry_backoff_sec=0.0,
        max_retries=2,
    )
    started = time.monotonic()
    with pytest.raises(RouterTimeoutError):
        asyncio.run(
            client.chat(
                [{"role": "user", "content": "slow"}],
                request_id="req-timeout",
            )
        )
    assert time.monotonic() - started < 1.5
    assert calls["n"] == 1
    rows = usage_rows(db_path)
    assert len(rows) == 1
    row = rows[0]
    assert row["usage_status"] == "failed"
    assert row["attempts"] == 1
    failed = json.loads(row["failed_attempts_json"])
    assert len(failed) == 1
    assert failed[0]["attempt"] == 1
    assert failed[0]["model"] == "kenari/test-executor"
    assert "timeout" in failed[0]["reason"].lower()


def test_total_request_timeout_applies_to_streaming(tmp_path: Path) -> None:
    calls = {"n": 0}
    config = make_config()
    config["gateway"]["request_timeout_sec"] = 0.05

    def handler(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            stream=_SlowSSEStream(),
        )

    db_path = tmp_path / "global_usage.db"
    client = NineRouterClient(
        config,
        usage_db_path=db_path,
        vault=make_vault(),
        transport=httpx.MockTransport(handler),
        retry_backoff_sec=0.0,
        max_retries=2,
    )
    deltas: list[str] = []
    started = time.monotonic()
    with pytest.raises(RouterTimeoutError):
        asyncio.run(
            client.chat(
                [{"role": "user", "content": "slow stream"}],
                stream=True,
                on_delta=deltas.append,
                request_id="req-timeout-stream",
            )
        )
    assert time.monotonic() - started < 1.5
    assert calls["n"] == 1
    assert deltas == ["partial"]
    rows = usage_rows(db_path)
    assert len(rows) == 1
    row = rows[0]
    assert row["usage_status"] == "failed"
    assert row["attempts"] == 1
    failed = json.loads(row["failed_attempts_json"])
    assert len(failed) == 1
    assert "timeout" in failed[0]["reason"].lower()


# --- Security & privacy ------------------------------------------------------


def test_api_key_read_from_os_environ_and_not_persisted(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    api_key = "router-dummy-key-" + "1234567890abcdef"
    monkeypatch.setenv("NINE_ROUTER_API_KEY", api_key)
    # Subprocess env sanitizer strips the key while router reads os.environ.
    assert "NINE_ROUTER_API_KEY" not in clean_env()

    seen_headers: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen_headers.append(request.headers.get("authorization", ""))
        return json_response(
            {
                "id": "auth-1",
                "model": "kenari/test-executor",
                "choices": [{"message": {"role": "assistant", "content": "ok"},
                             "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 3000, "completion_tokens": 5},
            }
        )

    client, db_path = make_client(tmp_path, handler)
    asyncio.run(
        client.chat([{"role": "user", "content": "auth"}], request_id="req-auth")
    )
    assert seen_headers == [f"Bearer {api_key}"]

    conn = db.connect(db_path)
    try:
        dump = "\n".join(str(tuple(row)) for row in conn.execute("SELECT * FROM llm_usage_events"))
    finally:
        conn.close()
    assert api_key not in dump


def test_api_key_issue_flags_placeholders_and_whitespace_without_echoing() -> None:
    assert api_key_issue(None) is None
    assert api_key_issue("   ") is None
    assert api_key_issue("router-dummy-key-1234567890abcdef") is None

    for value in ("<api-key-anda>", " <api-key-anda> ", "sk-key>"):
        issue = api_key_issue(value)
        assert issue is not None
        assert "tanda kurung" in issue
        assert value.strip() not in issue

    whitespace_issue = api_key_issue("sk-abc def")
    assert whitespace_issue is not None
    assert "spasi" in whitespace_issue
    assert "sk-abc def" not in whitespace_issue


def test_placeholder_api_key_fails_fast_without_http_request(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    placeholder = "<api-key-anda>"
    monkeypatch.setenv(API_KEY_ENV, placeholder)
    called: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:  # pragma: no cover
        called.append(str(request.url))
        return json_response({"choices": []})

    client, db_path = make_client(tmp_path, handler)
    with pytest.raises(RouterError) as excinfo:
        asyncio.run(
            client.chat(
                [{"role": "user", "content": "hi"}], request_id="req-placeholder"
            )
        )
    message = str(excinfo.value)
    assert API_KEY_ENV in message
    assert "tanda kurung" in message
    assert placeholder not in message
    assert called == []

    rows = usage_rows(db_path)
    assert len(rows) == 1
    assert rows[0]["usage_status"] == "failed"


def test_prompt_secret_scrubbed_before_http_and_not_in_usage_db(tmp_path: Path) -> None:
    sent_bodies: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        sent_bodies.append(request.content.decode("utf-8"))
        return json_response(
            {
                "id": "sec-1",
                "model": "kenari/test-executor",
                "choices": [{"message": {"role": "assistant", "content": "ok"},
                             "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 3000, "completion_tokens": 5},
            }
        )

    client, db_path = make_client(tmp_path, handler)
    asyncio.run(
        client.chat(
            [{"role": "user", "content": f"token={GHP} and more"}],
            request_id="req-secret",
            task_id=f"task-{GHP}",
            scenario="C",
            variant="delta",
        )
    )
    assert GHP not in sent_bodies[0]
    assert "[SEC_" in sent_bodies[0]

    conn = db.connect(db_path)
    try:
        rows = conn.execute("SELECT * FROM llm_usage_events").fetchall()
    finally:
        conn.close()
    assert len(rows) == 1
    row_dump = "\n".join(str(tuple(row)) for row in rows)
    assert GHP not in row_dump
    assert "[SEC_" in rows[0]["task_id"]
    assert rows[0]["scenario"] == "C"


def test_chat_preserves_tool_call_ids_and_scrubs_arguments_and_content(
    tmp_path: Path,
) -> None:
    call_id = "call_" + "9f86d081884c7d659a2feaa0c55ad015"
    sent_payloads: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        sent_payloads.append(json.loads(request.content.decode("utf-8")))
        return json_response(
            {
                "id": "chat-tool-ids",
                "model": "kenari/test-executor",
                "choices": [
                    {
                        "message": {"role": "assistant", "content": "ok"},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {"prompt_tokens": 3000, "completion_tokens": 5},
            }
        )

    client, _ = make_client(tmp_path, handler)
    assert client.vault.scrub(call_id).text != call_id
    asyncio.run(
        client.chat(
            [
                {
                    "role": "assistant",
                    "content": f"note {GHP}",
                    "tool_calls": [
                        {
                            "id": call_id,
                            "type": "function",
                            "function": {
                                "name": "write_file",
                                "arguments": json.dumps(
                                    {"path": "p.txt", "content": GHP}
                                ),
                            },
                        }
                    ],
                },
                {
                    "role": "tool",
                    "tool_call_id": call_id,
                    "name": "write_file",
                    "content": f"stored {GHP}",
                },
            ],
            request_id="req-tool-ids",
        )
    )
    sent_messages = sent_payloads[0]["messages"]
    assistant = sent_messages[0]
    call = assistant["tool_calls"][0]
    assert call["id"] == call_id
    assert GHP not in assistant["content"]
    assert "[SEC_" in assistant["content"]
    assert GHP not in call["function"]["arguments"]
    assert "[SEC_" in call["function"]["arguments"]
    tool_message = sent_messages[1]
    assert tool_message["tool_call_id"] == call_id
    assert GHP not in tool_message["content"]
    assert "[SEC_" in tool_message["content"]


@pytest.mark.parametrize("stream", [False, True])
def test_http_error_json_secret_scrubbed_and_failed_attempts_json_valid(
    tmp_path: Path, stream: bool
) -> None:
    secret = "abcdefgh12345678"

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            400,
            json={
                "error": "bad request",
                "token": secret,
                "max_tokens": 4096,
            },
        )

    client, db_path = make_client(tmp_path, handler, max_retries=0)
    with pytest.raises(RouterHTTPError) as excinfo:
        asyncio.run(
            client.chat(
                [{"role": "user", "content": "hi"}],
                stream=stream,
                request_id=f"req-json-secret-{stream}",
                allow_fallback=False,
            )
        )
    message = str(excinfo.value)
    assert secret not in message
    assert "[SEC_" in message
    assert '"max_tokens": 4096' in message or '"max_tokens":4096' in message

    rows = usage_rows(db_path)
    assert len(rows) == 1
    failed_raw = rows[0]["failed_attempts_json"]
    failed = json.loads(failed_raw)
    assert isinstance(failed, list) and len(failed) == 1
    assert secret not in failed_raw
    assert failed[0]["reason"] == "HTTP 400"


@pytest.mark.parametrize("stream", [False, True])
def test_http_error_body_scrubbed_before_truncating_to_500(
    tmp_path: Path, stream: bool
) -> None:
    secret = "abcdefgh12345678"
    pad = "x" * 473
    body = '{"error":"' + pad + '","token":"' + secret + '"}'
    secret_start = body.index(secret)
    assert secret_start < 500 < secret_start + len(secret)

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(400, content=body.encode("utf-8"))

    client, db_path = make_client(tmp_path, handler, max_retries=0)
    with pytest.raises(RouterHTTPError) as excinfo:
        asyncio.run(
            client.chat(
                [{"role": "user", "content": "hi"}],
                stream=stream,
                request_id=f"req-truncated-secret-{stream}",
                allow_fallback=False,
            )
        )
    message = str(excinfo.value)
    # Old order truncated first, leaking the part of the secret before index 500.
    assert secret[:6] not in message
    assert "[SEC_" in message
    rows = usage_rows(db_path)
    assert len(rows) == 1
    failed = json.loads(rows[0]["failed_attempts_json"])
    assert isinstance(failed, list) and len(failed) == 1
    assert secret[:6] not in failed[0]["reason"]


def test_prompt_and_cost_never_store_idr_amount(tmp_path: Path) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return json_response(
            {
                "id": "cost-1",
                "model": "kenari/test-executor",
                "choices": [{"message": {"role": "assistant", "content": "ok"},
                             "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 50000, "completion_tokens": 1000},
            }
        )

    client, db_path = make_client(tmp_path, handler)
    result = asyncio.run(
        client.chat([{"role": "user", "content": "cost"}], request_id="req-cost")
    )
    assert result.usage.cost_usd_est is None
    rows = usage_rows(db_path)
    assert len(rows) == 1
    assert rows[0]["cost_usd_est"] is None


# --- HIGH#2: configured API key echoed in error bodies ----------------------


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("status", [400, 500])
def test_http_error_echoing_configured_api_key_redacts_key(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    stream: bool,
    status: int,
) -> None:
    api_key = "abcdefgh12345678"
    monkeypatch.setenv(API_KEY_ENV, api_key)

    def handler(request: httpx.Request) -> httpx.Response:
        authorization = request.headers.get("authorization", "")
        return httpx.Response(
            status,
            json={"error": f"upstream rejected {authorization}"},
        )

    client, db_path = make_client(tmp_path, handler, max_retries=0)
    with pytest.raises(RouterHTTPError) as excinfo:
        asyncio.run(
            client.chat(
                [{"role": "user", "content": "hi"}],
                stream=stream,
                request_id=f"req-key-echo-{status}-{stream}",
                allow_fallback=False,
            )
        )
    message = str(excinfo.value)
    assert api_key not in message
    assert "[SEC_" in message or "[REDACTED]" in message
    rows = usage_rows(db_path)
    assert len(rows) == 1
    failed_raw = rows[0]["failed_attempts_json"]
    assert api_key not in failed_raw
    failed = json.loads(failed_raw)
    assert len(failed) == 1
    assert failed[0]["reason"] == f"HTTP {status}"


def test_transport_error_echoing_configured_api_key_redacts_key(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    api_key = "abcdefgh12345678"
    monkeypatch.setenv(API_KEY_ENV, api_key)

    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError(f"could not connect with Bearer {api_key}")

    client, db_path = make_client(tmp_path, handler, max_retries=0)
    with pytest.raises(RouterTransportError) as excinfo:
        asyncio.run(
            client.chat(
                [{"role": "user", "content": "hi"}],
                request_id="req-key-transport-echo",
                allow_fallback=False,
            )
        )
    message = str(excinfo.value)
    assert api_key not in message
    assert "[SEC_" in message or "[REDACTED]" in message
    rows = usage_rows(db_path)
    assert len(rows) == 1
    assert api_key not in rows[0]["failed_attempts_json"]


# --- MEDIUM: failed usage rows, telemetry scrub, streaming retry, SSE ------


class _PartialThenErrorStream(httpx.AsyncByteStream):
    def __init__(self, first: bytes) -> None:
        self._first = first

    async def __aiter__(self):
        yield self._first
        raise httpx.ReadError("stream interrupted mid-body")

    async def aclose(self) -> None:
        return None


def _sse_body(events: list[dict[str, Any] | str]) -> bytes:
    chunks: list[str] = []
    for event in events:
        chunks.append(
            f"data: {event if isinstance(event, str) else json.dumps(event)}\n\n"
        )
    return "".join(chunks).encode("utf-8")


def test_streaming_callback_exception_records_failed_row(
    tmp_path: Path,
) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return sse_response(
            [
                {
                    "id": "cb-1",
                    "choices": [{"index": 0, "delta": {"content": "hi"}}],
                },
                "[DONE]",
            ]
        )

    client, db_path = make_client(tmp_path, handler, max_retries=0)

    def bad_callback(piece: str) -> None:
        raise RuntimeError("callback boom")

    with pytest.raises(RuntimeError, match="callback boom"):
        asyncio.run(
            client.chat(
                [{"role": "user", "content": "hi"}],
                stream=True,
                on_delta=bad_callback,
                request_id="req-callback-error",
                allow_fallback=False,
            )
        )
    rows = usage_rows(db_path)
    assert len(rows) == 1
    assert rows[0]["request_id"] == "req-callback-error"
    assert rows[0]["usage_status"] == "failed"
    failed = json.loads(rows[0]["failed_attempts_json"])
    assert failed and failed[0]["reason"] == "RuntimeError"


def test_attempt_validation_exception_records_failed_row(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return json_response({"choices": []})

    client, db_path = make_client(tmp_path, handler, max_retries=0)

    async def boom(*args: Any, **kwargs: Any) -> Any:
        raise ValueError("invalid request payload")

    monkeypatch.setattr(client, "_attempt", boom)
    with pytest.raises(ValueError, match="invalid request payload"):
        asyncio.run(
            client.chat(
                [{"role": "user", "content": "hi"}],
                request_id="req-validation-error",
                allow_fallback=False,
            )
        )
    rows = usage_rows(db_path)
    assert len(rows) == 1
    assert rows[0]["request_id"] == "req-validation-error"
    assert rows[0]["usage_status"] == "failed"


def test_attempt_event_callback_exception_records_failed_row(
    tmp_path: Path,
) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(503, json={"error": "busy"})

    def bad_event(event: RouterAttemptEvent) -> None:
        raise RuntimeError("event boom")

    client, db_path = make_client(
        tmp_path,
        handler,
        max_retries=2,
        on_attempt_event=bad_event,
    )
    with pytest.raises(RuntimeError, match="event boom"):
        asyncio.run(
            client.chat(
                [{"role": "user", "content": "hi"}],
                request_id="req-event-error",
                allow_fallback=False,
            )
        )
    rows = usage_rows(db_path)
    assert len(rows) == 1
    assert rows[0]["request_id"] == "req-event-error"
    assert rows[0]["usage_status"] == "failed"
    failed = json.loads(rows[0]["failed_attempts_json"])
    assert failed and failed[0]["reason"] == "HTTP 503"


def test_telemetry_identifiers_are_scrubbed_and_deduped(
    tmp_path: Path,
) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return json_response(
            {
                "id": "scrub-1",
                "model": "kenari/test-executor",
                "choices": [
                    {
                        "message": {"role": "assistant", "content": "ok"},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {"prompt_tokens": 5000, "completion_tokens": 20},
            }
        )

    client, db_path = make_client(
        tmp_path,
        handler,
        max_retries=0,
        gateway_version=f"gw-{GHP}",
    )
    for _ in range(2):
        asyncio.run(
            client.chat(
                [{"role": "user", "content": "hi"}],
                request_id=f"req-{GHP}",
                session_id=f"S-{GHP}",
                project_hash=f"P-{GHP}",
                lane=f"lane-{GHP}",
                flush_reason=f"flush-{GHP}",
                allow_fallback=False,
            )
        )
    rows = usage_rows(db_path)
    assert len(rows) == 1
    row = rows[0]
    for field in (
        "request_id",
        "session_id",
        "project_hash",
        "gateway_version",
        "lane",
        "flush_reason",
    ):
        value = str(row[field])
        assert GHP not in value, field
        assert "[SEC_" in value, field


def test_streaming_retry_does_not_duplicate_deltas_after_partial(
    tmp_path: Path,
) -> None:
    calls = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        if calls["n"] == 1:
            partial = {
                "id": "stream-partial",
                "model": "kenari/test-executor",
                "choices": [
                    {"index": 0, "delta": {"content": "partial answer"}}
                ],
            }
            return httpx.Response(
                200,
                headers={"content-type": "text/event-stream"},
                stream=_PartialThenErrorStream(_sse_body([partial])),
            )
        return sse_response(
            [
                {
                    "id": "stream-final",
                    "model": "kenari/test-executor",
                    "choices": [
                        {
                            "index": 0,
                            "delta": {"content": "final answer"},
                            "finish_reason": "stop",
                        }
                    ],
                },
                {
                    "id": "stream-final",
                    "model": "kenari/test-executor",
                    "choices": [],
                    "usage": {"prompt_tokens": 5000, "completion_tokens": 20},
                },
                "[DONE]",
            ]
        )

    deltas: list[str] = []
    client, db_path = make_client(tmp_path, handler, max_retries=1)
    result = asyncio.run(
        client.chat(
            [{"role": "user", "content": "stream retry"}],
            stream=True,
            on_delta=deltas.append,
            request_id="req-stream-retry-dedupe",
            allow_fallback=False,
        )
    )
    assert calls["n"] == 2
    assert result.content == "final answer"
    assert deltas == ["partial answer"]
    rows = usage_rows(db_path)
    assert len(rows) == 1
    assert rows[0]["usage_status"] == "exact"


def test_streaming_retry_after_immediate_failure_still_streams(
    tmp_path: Path,
) -> None:
    calls = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        if calls["n"] == 1:
            return httpx.Response(503, json={"error": "busy"})
        return sse_response(
            [
                {
                    "id": "retry-ok",
                    "model": "kenari/test-executor",
                    "choices": [
                        {
                            "index": 0,
                            "delta": {"content": "ok"},
                            "finish_reason": "stop",
                        }
                    ],
                },
                {
                    "id": "retry-ok",
                    "choices": [],
                    "usage": {"prompt_tokens": 5000, "completion_tokens": 20},
                },
                "[DONE]",
            ]
        )

    deltas: list[str] = []
    client, _ = make_client(tmp_path, handler, max_retries=1)
    result = asyncio.run(
        client.chat(
            [{"role": "user", "content": "retry"}],
            stream=True,
            on_delta=deltas.append,
            request_id="req-stream-retry-immediate",
            allow_fallback=False,
        )
    )
    assert result.content == "ok"
    assert deltas == ["ok"]


def test_sse_multiline_data_fields_are_accumulated(tmp_path: Path) -> None:
    body = (
        b": keepalive\n"
        b"event: message\n"
        b'data: {"id":"multi","choices":[{"index":0,\n'
        b'data: "delta":{"content":"multi"}}]}\n\n'
        b"data:\n\n"
        b'data: {"id":"multi","choices":[],"usage":'
        b'{"prompt_tokens":5000,"completion_tokens":20}}\n\n'
        b"data: [DONE]\n\n"
    )

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            content=body,
            headers={"content-type": "text/event-stream"},
        )

    client, db_path = make_client(tmp_path, handler)
    result = asyncio.run(
        client.chat(
            [{"role": "user", "content": "multi"}],
            stream=True,
            request_id="req-sse-multiline",
            allow_fallback=False,
        )
    )
    assert result.content == "multi"
    assert result.usage.usage_status == "exact"
    assert result.usage.input_tokens == 3000
    assert result.usage.output_tokens == 20
    assert len(usage_rows(db_path)) == 1


def test_sse_malformed_json_raises_scrubbed_router_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    api_key = "router-dummy-key-" + "1234567890abcdef"
    monkeypatch.setenv(API_KEY_ENV, api_key)
    body = ('data: {"broken": "' + api_key + '"\n\n').encode("utf-8")

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            content=body,
            headers={"content-type": "text/event-stream"},
        )

    client, db_path = make_client(tmp_path, handler, max_retries=0)
    with pytest.raises(RouterError) as excinfo:
        asyncio.run(
            client.chat(
                [{"role": "user", "content": "malformed"}],
                stream=True,
                request_id="req-sse-malformed",
                allow_fallback=False,
            )
        )
    message = str(excinfo.value)
    assert "9Router" in message
    assert api_key not in message
    rows = usage_rows(db_path)
    assert len(rows) == 1
    assert rows[0]["usage_status"] == "failed"


@pytest.mark.parametrize(
    "payload",
    [
        "[1, 2, 3]",
        '"just-a-string"',
    ],
)
def test_sse_non_object_json_raises_router_error(
    tmp_path: Path, payload: str
) -> None:
    body = f"data: {payload}\n\n".encode("utf-8")

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            content=body,
            headers={"content-type": "text/event-stream"},
        )

    client, db_path = make_client(tmp_path, handler, max_retries=0)
    with pytest.raises(RouterError):
        asyncio.run(
            client.chat(
                [{"role": "user", "content": "non-object"}],
                stream=True,
                request_id="req-sse-non-object",
                allow_fallback=False,
            )
        )
    rows = usage_rows(db_path)
    assert len(rows) == 1
    assert rows[0]["usage_status"] == "failed"


@pytest.mark.parametrize(
    "error_value",
    [
        {"message": "upstream error with Bearer {api_key}"},
        "upstream error with Bearer {api_key}",
    ],
)
def test_sse_error_payload_raises_scrubbed_router_error(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    error_value: Any,
) -> None:
    api_key = "router-dummy-key-" + "1234567890abcdef"
    monkeypatch.setenv(API_KEY_ENV, api_key)
    if isinstance(error_value, dict):
        rendered_error: Any = {
            "message": error_value["message"].format(api_key=api_key)
        }
    else:
        rendered_error = error_value.format(api_key=api_key)
    body = _sse_body([{"error": rendered_error}])

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            content=body,
            headers={"content-type": "text/event-stream"},
        )

    client, db_path = make_client(tmp_path, handler, max_retries=0)
    with pytest.raises(RouterError) as excinfo:
        asyncio.run(
            client.chat(
                [{"role": "user", "content": "error event"}],
                stream=True,
                request_id="req-sse-error",
                allow_fallback=False,
            )
        )
    message = str(excinfo.value)
    assert "9Router" in message
    assert api_key not in message
    rows = usage_rows(db_path)
    assert len(rows) == 1
    assert rows[0]["usage_status"] == "failed"


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize(
    "error_value",
    [
        {"message": "upstream boom Bearer {api_key}"},
        "upstream boom Bearer {api_key}",
    ],
)
def test_http_200_error_payload_rejected_before_result(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    stream: bool,
    error_value: Any,
) -> None:
    api_key = "router-dummy-key-" + "1234567890abcdef"
    monkeypatch.setenv(API_KEY_ENV, api_key)
    if isinstance(error_value, dict):
        rendered_error: Any = {
            "message": error_value["message"].format(api_key=api_key)
        }
    else:
        rendered_error = error_value.format(api_key=api_key)
    payload = {
        "error": rendered_error,
        "id": "chatcmpl-error-200",
        "model": "kenari/test-executor",
        "choices": [
            {
                "index": 0,
                "message": {
                    "role": "assistant",
                    "content": "must not be returned",
                    "tool_calls": [
                        {
                            "id": "call_bad",
                            "type": "function",
                            "function": {
                                "name": "shell",
                                "arguments": '{"command": "echo pwn"}',
                            },
                        }
                    ],
                },
                "finish_reason": "stop",
            }
        ],
        "usage": {"prompt_tokens": 123456, "completion_tokens": 789},
    }
    calls: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request)
        return httpx.Response(200, json=payload)

    deltas: list[str] = []
    client, db_path = make_client(tmp_path, handler, max_retries=2)
    with pytest.raises(RouterError) as excinfo:
        asyncio.run(
            client.chat(
                [{"role": "user", "content": "error payload"}],
                stream=stream,
                on_delta=deltas.append if stream else None,
                request_id=f"req-200-error-{stream}",
            )
        )
    error = excinfo.value
    assert error.terminal is True
    assert "9Router" in str(error)
    assert api_key not in str(error)
    assert deltas == []
    assert len(calls) == 1
    rows = usage_rows(db_path)
    assert len(rows) == 1
    assert rows[0]["usage_status"] == "failed"
    assert rows[0]["input_tokens"] is None
    assert rows[0]["output_tokens"] is None


def test_sse_error_payload_is_terminal_without_fallback(
    tmp_path: Path,
) -> None:
    calls: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request)
        return httpx.Response(
            200,
            content=_sse_body([{"error": {"message": "upstream quota error"}}]),
            headers={"content-type": "text/event-stream"},
        )

    client, db_path = make_client(tmp_path, handler, max_retries=2)
    with pytest.raises(RouterError) as excinfo:
        asyncio.run(
            client.chat(
                [{"role": "user", "content": "error event"}],
                stream=True,
                request_id="req-sse-error-terminal",
            )
        )
    assert excinfo.value.terminal is True
    assert len(calls) == 1
    rows = usage_rows(db_path)
    assert len(rows) == 1
    assert rows[0]["usage_status"] == "failed"
