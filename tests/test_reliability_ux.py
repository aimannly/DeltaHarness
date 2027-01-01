"""Regression tests for the reliability and TUI UX items in HANDOFF-UPDATES."""

from __future__ import annotations

import asyncio
import copy
import json
import re
from io import StringIO
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import httpx
import pytest
from rich.console import Console
from textual.widgets import RichLog

from delta_harness import awareness
from delta_harness import onboarding
from delta_harness import reasoning
from delta_harness import usage as usage_mod
from delta_harness.cli import HarnessSession, MeterState
from delta_harness.compiler.vault import LocalTokenVault
from delta_harness.config import ConfigError, load_config
from delta_harness.guard import BudgetGuard
from delta_harness.ledger import db
from delta_harness.router import (
    NineRouterClient,
    UsageMetrics,
    normalize_usage,
)
from delta_harness.tui import adapter as tui_adapter
from delta_harness.tui import events as ev
from delta_harness.tui import render
from delta_harness.tui.app import CockpitApp, CommandOverlayModal, PickerModal
from delta_harness.tui.state import CockpitState, reduce_event

CONFIG_PATH = Path(__file__).resolve().parent / "fixtures" / "harness.config.json"
DUMMY_KEY = "unit-test-" + "router-token-1234567890"


def _vault() -> LocalTokenVault:
    return LocalTokenVault(
        include_repo_git_shas=False, include_lockfile_hashes=False
    )


def _raw_config() -> dict[str, Any]:
    return json.loads(CONFIG_PATH.read_text(encoding="utf-8"))


def _write_config(tmp_path: Path, data: dict[str, Any]) -> Path:
    path = tmp_path / "harness.config.json"
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")
    return path


def _make_client(
    tmp_path: Path,
    handler: Any,
    config: dict[str, Any],
    **kwargs: Any,
) -> NineRouterClient:
    return NineRouterClient(
        config,
        usage_db_path=tmp_path / "usage.db",
        vault=_vault(),
        transport=httpx.MockTransport(handler),
        **kwargs,
    )


class _FakeClient:
    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []

    async def chat(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        raise AssertionError("unexpected LLM request")

    async def aclose(self) -> None:
        return None


def _make_session(
    tmp_path: Path,
    *,
    config_path: Path = CONFIG_PATH,
    config: dict[str, Any] | None = None,
    client: Any | None = None,
    session_id: str = "S-reliability",
) -> HarnessSession:
    ws = tmp_path / "ws"
    ws.mkdir(parents=True, exist_ok=True)
    stream = StringIO()
    console = Console(
        file=stream, width=220, force_terminal=False, color_system=None
    )
    return HarnessSession(
        config=config if config is not None else load_config(config_path),
        config_path=config_path,
        workspace=ws,
        client=client if client is not None else _FakeClient(),
        console=console,
        interactive=True,
        session_id=session_id,
        ledger_path=tmp_path / "ledger.db",
        usage_db_path=tmp_path / "usage.db",
    )


def _ok_response(model: str, content: str = "ok") -> httpx.Response:
    return httpx.Response(
        200,
        json={
            "id": "req-ok",
            "model": model,
            "choices": [
                {
                    "message": {"role": "assistant", "content": content},
                    "finish_reason": "stop",
                }
            ],
            "usage": {"prompt_tokens": 4000, "completion_tokens": 20},
        },
    )


# --- 1. Router retry/backoff configuration -----------------------------------


def test_router_retry_settings_defaults_config_override_and_reload(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("NINE_ROUTER_API_KEY", DUMMY_KEY)
    base = copy.deepcopy(load_config(CONFIG_PATH))
    base.get("runtime", {}).pop("max_retries", None)
    base.get("runtime", {}).pop("retry_backoff_sec", None)

    client = _make_client(tmp_path, lambda req: _ok_response("m"), base)
    assert client.max_retries == 2
    assert client.retry_backoff_sec == pytest.approx(0.5)

    configured = copy.deepcopy(base)
    configured["runtime"]["max_retries"] = 1
    configured["runtime"]["retry_backoff_sec"] = 0.25
    client.reload_config(configured)
    assert client.max_retries == 1
    assert client.retry_backoff_sec == pytest.approx(0.25)

    # Explicit constructor kwargs win over config values.
    overridden = _make_client(
        tmp_path,
        lambda req: _ok_response("m"),
        configured,
        max_retries=4,
        retry_backoff_sec=0.0,
    )
    assert overridden.max_retries == 4
    assert overridden.retry_backoff_sec == 0.0

    # router section takes precedence over runtime.
    routed = copy.deepcopy(base)
    routed["runtime"]["max_retries"] = 3
    routed["runtime"]["retry_backoff_sec"] = 1.5
    routed["router"] = {"max_retries": 0, "retry_backoff_sec": 2.0}
    client.reload_config(routed)
    assert client.max_retries == 0
    assert client.retry_backoff_sec == pytest.approx(2.0)


def test_router_retry_backoff_is_exponential_and_capped(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("NINE_ROUTER_API_KEY", DUMMY_KEY)
    config = copy.deepcopy(load_config(CONFIG_PATH))
    config["runtime"]["max_retries"] = 2
    config["runtime"]["retry_backoff_sec"] = 0.5
    config["models"]["executor"].pop("fallback", None)

    calls: list[int] = []
    delays: list[float] = []

    async def fake_sleep(delay: float) -> None:
        delays.append(delay)

    monkeypatch.setattr("delta_harness.router.asyncio.sleep", fake_sleep)

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(1)
        if len(calls) < 3:
            return httpx.Response(503, json={"error": "busy"})
        return _ok_response("kenari/test-executor")

    client = _make_client(tmp_path, handler, config)
    result = asyncio.run(
        client.chat(
            [{"role": "user", "content": "retry"}],
            request_id="req-backoff",
        )
    )
    assert result.content == "ok"
    assert len(calls) == 3
    assert delays == [0.5, 1.0]

    # Exponential backoff is capped at 30 seconds.
    delays.clear()
    calls.clear()
    config["runtime"]["retry_backoff_sec"] = 20.0
    client.reload_config(config)
    fail_client = _make_client(
        tmp_path,
        lambda req: httpx.Response(503, json={"error": "busy"}),
        config,
    )
    with pytest.raises(Exception):
        asyncio.run(
            fail_client.chat(
                [{"role": "user", "content": "busy"}],
                request_id="req-backoff-cap",
            )
        )
    assert delays == [20.0, 30.0]


@pytest.mark.parametrize(
    ("section", "key", "value"),
    [
        ("guard", "max_turns_per_task", 0),
        ("guard", "max_turns_per_task", -1),
        ("guard", "max_tokens_per_task", 0),
        ("guard", "max_same_error", "3"),
        ("guard", "max_tokens_per_day", True),
        ("runtime", "max_retries", -1),
        ("runtime", "max_retries", True),
        ("runtime", "retry_backoff_sec", -0.5),
        ("runtime", "retry_backoff_sec", "0.5"),
        ("router", "max_retries", 1.5),
    ],
)
def test_load_config_rejects_invalid_guard_and_retry_limits(
    tmp_path: Path, section: str, key: str, value: Any
) -> None:
    data = _raw_config()
    data.setdefault(section, {})[key] = value
    path = _write_config(tmp_path, data)
    with pytest.raises(ConfigError, match=re.escape(f"{section}.{key}")):
        load_config(path)


# --- 6. Guard limits are configurable + validated ----------------------------


def test_guard_limits_are_user_configurable_and_reloadable(tmp_path: Path) -> None:
    data = _raw_config()
    data["guard"].update(
        {
            "max_turns_per_task": 7,
            "max_tokens_per_task": 12345,
            "max_same_error": 2,
            "max_tokens_per_day": 54321,
        }
    )
    config = load_config(_write_config(tmp_path, data))
    guard = BudgetGuard(config, usage_db_path=None)
    assert guard.max_turns_per_task == 7
    assert guard.max_tokens_per_task == 12345
    assert guard.max_same_error == 2
    assert guard.max_tokens_per_day == 54321

    updated = copy.deepcopy(config)
    updated["guard"]["max_turns_per_task"] = 15
    guard.reload_config(updated)
    assert guard.max_turns_per_task == 15
    assert guard.max_tokens_per_task == 12345

    with pytest.raises(ConfigError, match="guard.max_turns_per_task"):
        guard.reload_config({"guard": {"max_turns_per_task": 0}})


# --- 2. Cache alarm lifecycle suppression ------------------------------------


def test_cache_break_alarm_skips_disabled_expired_and_fresh_write() -> None:
    prefix = "a" * 64
    alarm = awareness.CacheBreakAlarm()

    # Disabled caching clears the baseline and never alarms.
    alarm.record(input_tokens=1000, cached_tokens=900, prefix_hash=prefix, now=100.0)
    assert (
        alarm.record(
            input_tokens=1000,
            cached_tokens=0,
            prefix_hash=prefix,
            cache_status="disabled",
            now=110.0,
        )
        is None
    )

    # TTL expired before the new response: expected provider eviction, no alarm.
    assert (
        alarm.record(
            input_tokens=1000,
            cached_tokens=900,
            prefix_hash=prefix,
            expires_at=200.0,
            now=120.0,
        )
        is None
    )
    assert (
        alarm.record(
            input_tokens=1000,
            cached_tokens=0,
            prefix_hash=prefix,
            expires_at=500.0,
            now=250.0,
        )
        is None
    )

    # Fresh cache write with zero read (e.g. model switch/expiry) is not a break.
    assert (
        alarm.record(
            input_tokens=1000,
            cached_tokens=900,
            prefix_hash=prefix,
            expires_at=1000.0,
            now=300.0,
        )
        is None
    )
    assert (
        alarm.record(
            input_tokens=1000,
            cached_tokens=0,
            cache_write_tokens=900,
            prefix_hash=prefix,
            expires_at=1300.0,
            now=310.0,
        )
        is None
    )

    # A genuine mid-TTL drop still alarms.
    assert (
        alarm.record(
            input_tokens=1000,
            cached_tokens=900,
            prefix_hash=prefix,
            expires_at=2000.0,
            now=400.0,
        )
        is None
    )
    message = alarm.record(
        input_tokens=1000,
        cached_tokens=100,
        prefix_hash=prefix,
        expires_at=2300.0,
        now=450.0,
    )
    assert message is not None
    assert "Alarm cache pecah" in message
    assert "turun 80.0 poin" in message


# --- 3. Inspector total and status-bar context total sync --------------------


def test_reducer_syncs_status_and_inspector_totals() -> None:
    vault = _vault()
    state = CockpitState()
    reduce_event(
        state,
        ev.UsageEvent(
            model_id=vault.scrub("m/x"),
            lane=vault.scrub("executor"),
            usage_status=vault.scrub("exact"),
            input_tokens=21_900,
            cached_tokens=400,
            output_tokens=100,
            context_limit=120_000,
            output_limit=16_000,
            turns_used=1,
            max_turns_per_task=30,
            task_budget_used=900.0,
            max_tokens_per_task=500_000,
            session_cost_idr=1.5,
            cost_unknown=False,
            currency=vault.scrub("IDR"),
            meter_lines=(vault.scrub("Konteks: 21.9k / 120k token"),),
        ),
    )
    assert state.context_tokens == 21_900
    assert state.inspector_total_tokens == 21_900

    reduce_event(
        state,
        ev.InspectionSnapshotEvent(
            capsule_pinned=vault.scrub("Pinned 100 tok"),
            capsule_frozen=vault.scrub("Frozen 200 tok"),
            capsule_window=vault.scrub("Window 300 tok"),
            pinned_hash=vault.scrub("abcdef123456"),
            epoch_number=1,
            context_limit=120_000,
            fence_tokens=100_000,
            total_tokens=18_100,
            budget_lines=(),
            file_ledger=(),
            jit_rules=(),
            receipts=(),
            context_text=vault.scrub("Rincian konteks"),
            usage_text=vault.scrub("Usage 1 hari"),
        ),
    )
    assert state.context_tokens == 18_100
    assert state.inspector_total_tokens == 18_100
    status = str(render.render_status_bar(state, width=134))
    inspector = str(render.render_inspector(state, "Kapsul"))
    assert "18.1k" in status
    assert "18.1k" in inspector


def test_inspector_snapshot_total_matches_context_breakdown(tmp_path: Path) -> None:
    session = _make_session(tmp_path)
    try:
        snapshot = tui_adapter.collect_inspector_snapshot(session)
        breakdown = session.context_breakdown()
    finally:
        session.close()
    assert snapshot.tool_schema_tokens is not None
    assert snapshot.tool_schema_tokens > 0
    assert snapshot.tool_schema_count == len(session.tool_schemas)
    assert snapshot.total_tokens == breakdown.total
    assert snapshot.total_tokens == (
        int(snapshot.pinned_tokens or 0)
        + int(snapshot.frozen_tokens or 0)
        + int(snapshot.window_tokens or 0)
        + int(snapshot.tool_schema_tokens)
    )


# --- 4. Non-Claude Anthropic models must not receive output_config -----------


def test_non_claude_anthropic_plan_sends_no_reasoning_fields() -> None:
    for preset, protocol in (("anthropic", "anthropic"), (None, "anthropic")):
        caps = reasoning.resolve_reasoning_capabilities(
            provider_preset=preset,
            model_id="glm-4-7-flash:free",
            protocol=protocol,
        )
        assert caps.supported == ()
        plan = reasoning.plan_reasoning("low", caps, model_id="glm-4-7-flash:free")
        assert plan.effective is None
        assert dict(plan.fields) == {}
        assert plan.wire == "anthropic"

    claude = reasoning.resolve_reasoning_capabilities(
        provider_preset="anthropic",
        model_id="claude-sonnet-4-6",
        protocol="anthropic",
    )
    claude_plan = reasoning.plan_reasoning("low", claude, model_id="claude-sonnet-4-6")
    assert claude_plan.fields.get("output_config") == {"effort": "low"}


def test_router_anthropic_non_claude_body_omits_output_config(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("ANTHROPIC_API_KEY", DUMMY_KEY)
    config = {
        "providers": {
            "kenari": {
                "type": "anthropic",
                "base_url": "https://api.kenari.id",
                "api_key": "{env:ANTHROPIC_API_KEY}",
            }
        },
        "models": {
            "default_single_lane_role": "executor",
            "planner": {
                "provider": "kenari",
                "id": "glm-4-7-flash:free",
                "context_limit": 100000,
                "output_limit": 8000,
            },
            "executor": {
                "provider": "kenari",
                "id": "glm-4-7-flash:free",
                "context_limit": 100000,
                "output_limit": 8000,
                "reasoning_effort": "low",
            },
        },
        "runtime": {"global_usage_db": None},
    }
    seen: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(json.loads(request.content.decode("utf-8")))
        return httpx.Response(
            200,
            json={
                "id": "msg-1",
                "type": "message",
                "role": "assistant",
                "model": "glm-4-7-flash:free",
                "content": [{"type": "text", "text": "ok"}],
                "stop_reason": "end_turn",
                "usage": {"input_tokens": 10, "output_tokens": 2},
            },
        )

    client = _make_client(
        tmp_path,
        handler,
        config,
        max_retries=0,
        retry_backoff_sec=0.0,
        allow_insecure_host_keys=True,
    )
    asyncio.run(
        client.chat(
            [{"role": "user", "content": "hi"}],
            request_id="req-non-claude-anthropic",
        )
    )
    assert seen
    body = seen[0]
    assert "output_config" not in body
    assert "thinking" not in body


# --- 7. Free cache pricing + TUI marker --------------------------------------


def test_free_cache_pricing_binding_provider_and_meter(tmp_path: Path) -> None:
    config = copy.deepcopy(load_config(CONFIG_PATH))
    config["models"]["executor"]["cache_free"] = True
    pricing = usage_mod.pricing_from_config(config, "kenari/test-executor")
    assert pricing is not None
    assert pricing.cache_free is True
    assert pricing.price_hit_per_1m == 0.0
    assert pricing.price_write_per_1m == 0.0
    assert pricing.price_miss_per_1m == 1500.0

    # Provider-level cache_free flag works as well.
    config_provider = copy.deepcopy(load_config(CONFIG_PATH))
    config_provider["models"]["executor"]["provider"] = "kenari"
    config_provider["providers"] = {
        "kenari": {
            "type": "anthropic",
            "base_url": "https://api.kenari.id",
            "api_key": "{env:ANTHROPIC_API_KEY}",
            "cache_free": True,
        }
    }
    provider_pricing = usage_mod.pricing_from_config(
        config_provider, "kenari/test-executor", "kenari"
    )
    assert provider_pricing is not None
    assert provider_pricing.cache_free is True
    assert provider_pricing.price_hit_per_1m == 0.0
    assert provider_pricing.price_write_per_1m == 0.0

    # MeterState excludes free cache read/write from the IDR estimate.
    guard = BudgetGuard(config_provider, usage_db_path=None)
    meter = MeterState(
        config=config_provider,
        guard=guard,
        active_model_id="kenari/test-executor",
        context_limit=120_000,
        output_limit=16_000,
    )
    usage = UsageMetrics(
        input_tokens=1000,
        cached_tokens=400,
        cache_write_tokens=100,
        output_tokens=100,
        usage_status="exact",
        t_miss=500,
    )
    assert meter.cache_is_free() is True
    meter.update(SimpleNamespace(usage=usage))
    lines = meter.lines()
    assert "Cache hit: 40.0% (gratis)" in lines
    # 500 miss * 1500 + 100 out * 5500 = 1,300,000 / 1e6 = 1.30 IDR.
    assert meter.session_cost_idr == pytest.approx(1.30)

    # Usage report uses the same free-cache pricing.
    db_path = tmp_path / "usage-free-cache.db"
    db.init_global_usage_db(db_path)
    conn = db.connect(db_path)
    try:
        db.insert_usage_event(
            conn,
            request_id="req-free-cache",
            project_hash="project",
            session_id="S-free-cache",
            execution_mode="coding",
            agent_tier="executor",
            provider="kenari",
            model_id="kenari/test-executor",
            source="delta_harness",
            input_tokens=1000,
            cached_tokens=400,
            cache_write_tokens=100,
            output_tokens=100,
            usage_status="exact",
            recorded_date="2026-12-24",
        )
        conn.commit()
        report = usage_mod.build_usage_report(
            conn,
            days=1,
            today="2026-12-24",
            config=config_provider,
        )
    finally:
        conn.close()
    assert report.totals.cost_idr == pytest.approx(1.30)

    # TUI status bar marks free cache.
    state = CockpitState(cache_ratio=0.4, cache_free=True)
    assert "gratis" in str(render.render_status_bar(state, width=134))


# --- 8. Anthropic usage normalization ----------------------------------------


def test_anthropic_usage_normalization_totals_and_clamps_cache() -> None:
    metrics = normalize_usage(
        {
            "input_tokens": 20,
            "output_tokens": 15,
            "cache_read_input_tokens": 800,
            "cache_creation_input_tokens": 200,
        },
        buffer_tokens=0,
        protocol="anthropic",
    )
    assert metrics.usage_status == "exact"
    assert metrics.input_tokens == 1020
    assert metrics.cached_tokens == 800
    assert metrics.cache_write_tokens == 200
    assert metrics.t_miss == 20
    assert metrics.cached_tokens / metrics.input_tokens == pytest.approx(800 / 1020)

    buffered = normalize_usage(
        {
            "input_tokens": 20,
            "output_tokens": 15,
            "cache_read_input_tokens": 800,
            "cache_creation_input_tokens": 200,
        },
        buffer_tokens=100,
        protocol="anthropic",
    )
    assert buffered.input_tokens == 920
    assert buffered.cached_tokens == 800
    assert buffered.cache_write_tokens == 120
    assert buffered.t_miss == 0
    assert buffered.cached_tokens <= buffered.input_tokens
    assert buffered.cached_tokens + buffered.cache_write_tokens <= buffered.input_tokens


# --- 9/10. No hardcoded model + free model IDs accepted ----------------------


def test_default_config_has_no_hardcoded_muse_model_and_free_ids_parse() -> None:
    import delta_harness

    default_config = (
        Path(delta_harness.__file__).resolve().parent / "default_config.json"
    ).read_text(encoding="utf-8")
    assert "kenari/muse-ember-1-1" not in default_config
    fixture = CONFIG_PATH.read_text(encoding="utf-8")
    assert "kenari/muse-ember-1-1" not in fixture

    provider_config = {
        "providers": {
            "openrouter": {
                "preset": "openrouter",
                "type": "openai-compatible",
                "base_url": "https://openrouter.ai/api/v1",
                "api_key": "{env:OPENROUTER_API_KEY}",
            }
        },
        "models": {
            "executor": {"provider": "openrouter", "id": "qwen/qwen3:free"},
            "planner": {"provider": "openrouter", "id": "qwen/qwen3:free"},
        },
    }
    assert onboarding.parse_model_selection(
        provider_config,
        "qwen/qwen3:free",
        active_provider="openrouter",
    ) == ("openrouter", "qwen/qwen3:free")
    assert onboarding.parse_model_selection(
        provider_config,
        "openrouter:qwen/qwen3:free",
        active_provider="openrouter",
    ) == ("openrouter", "qwen/qwen3:free")

    # Legacy gateway-only config treats the whole model id (incl. ':free') as
    # the model id instead of an unknown provider prefix.
    assert onboarding.parse_model_selection(
        {"gateway": {"base_url": "http://localhost:20128/v1"}, "models": {}},
        "glm-4-7-flash:free",
    ) == (None, "glm-4-7-flash:free")


def test_zero_priced_provider_and_free_model_are_valid_config(tmp_path: Path) -> None:
    data = {
        "providers": {
            "openrouter": {
                "preset": "openrouter",
                "type": "openai-compatible",
                "base_url": "https://openrouter.ai/api/v1",
                "api_key": "{env:OPENROUTER_API_KEY}",
                "cache_free": True,
            }
        },
        "models": {
            "default_single_lane_role": "executor",
            "planner": {
                "provider": "openrouter",
                "id": "qwen/qwen3:free",
                "context_limit": 100000,
                "output_limit": 8000,
                "price_miss_per_1m": 0,
                "price_hit_per_1m": 0,
                "price_write_per_1m": 0,
                "price_out_per_1m": 0,
            },
            "executor": {
                "provider": "openrouter",
                "id": "qwen/qwen3:free",
                "context_limit": 100000,
                "output_limit": 8000,
                "price_miss_per_1m": 0,
                "price_hit_per_1m": 0,
                "price_write_per_1m": 0,
                "price_out_per_1m": 0,
            },
        },
        "runtime": {"global_usage_db": None},
    }
    config = load_config(_write_config(tmp_path, data))
    assert config["models"]["executor"]["id"] == "qwen/qwen3:free"


# --- 11. Dedicated TUI panel + transient notices -----------------------------


def test_render_command_panel_and_notice_line() -> None:
    vault = _vault()
    state = CockpitState()
    reduce_event(
        state,
        ev.ReportEvent(
            title=vault.scrub("Model"),
            text=vault.scrub("Model aktif: glm-4-7-flash:free"),
            kind="model",
        ),
    )
    assert state.command_panel_open is True
    assert state.command_panel_kind == "model"
    assert state.model_text == "Model aktif: glm-4-7-flash:free"
    panel = str(render.render_command_panel(state))
    assert "Model" in panel
    assert "Model aktif: glm-4-7-flash:free" in panel
    assert "esc tutup" in panel

    reduce_event(
        state,
        ev.WarningEvent(
            text=vault.scrub("Model tidak dapat diganti: nomor tidak tersedia"),
            source="model",
            level="error",
            transient=True,
        ),
    )
    assert state.notice_level == "error"
    assert state.notice_source == "model"
    seq = state.notice_seq
    reduce_event(
        state,
        ev.WarningEvent(
            text=vault.scrub("Model tidak dapat diganti: nomor tidak tersedia"),
            source="model",
            level="error",
            transient=True,
        ),
    )
    assert state.notice_seq == seq + 1
    notice = str(render.render_notice_line(state))
    assert "Model tidak dapat diganti" in notice


def test_pilot_commands_open_dedicated_panels_and_errors_are_transient(
    tmp_path: Path,
) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise AssertionError("local slash commands must not call the LLM")

    ws = tmp_path / "ws"
    ws.mkdir()
    client = NineRouterClient(
        load_config(CONFIG_PATH),
        usage_db_path=tmp_path / "usage.db",
        vault=_vault(),
        transport=httpx.MockTransport(handler),
        retry_backoff_sec=0.0,
        max_retries=0,
    )
    app = CockpitApp(
        config_path=CONFIG_PATH,
        workspace=ws,
        client=client,
        session_id="S-panels",
        ledger_path=tmp_path / "ledger.db",
        usage_db_path=tmp_path / "usage.db",
    )

    async def wait_until(predicate: Any, pilot: Any, timeout: float = 8.0) -> None:
        loop = asyncio.get_running_loop()
        deadline = loop.time() + timeout
        while not predicate():
            if loop.time() >= deadline:
                raise AssertionError("timed out waiting for cockpit state")
            await pilot.pause(0.05)

    async def run() -> None:
        async with app.run_test(size=(120, 30)) as pilot:
            await wait_until(lambda: app.state.session_id == "S-panels", pilot)
            composer = app.query_one("#composer")
            for command, expected_kind, expected_text in (
                ("/context", "context", "Rincian Konteks"),
                ("/usage 1", "usage", "Laporan Usage"),
            ):
                composer.value = command
                composer.focus()
                await pilot.press("enter")
                await wait_until(
                    lambda: isinstance(app.screen, CommandOverlayModal), pilot
                )
                overlay_text = str(
                    app.screen.query_one("#overlay-body").render()
                )
                if expected_kind == "context":
                    assert "Kapasitas Kapsul" in overlay_text
                    assert "Cache Prefix" in overlay_text
                else:
                    assert "Status Usage" in overlay_text
                # /context and /usage never populate the legacy bottom panel.
                assert app.state.command_panel_open is False
                assert not app.query_one("#command-panel-slot").has_class("has-panel")
                assert not str(
                    app.query_one("#command-panel").render()
                ).strip()
                await pilot.press("escape")
                await wait_until(
                    lambda: not isinstance(app.screen, CommandOverlayModal),
                    pilot,
                )
                composer.focus()

            # Bare /model opens the clickable model picker modal.
            composer.value = "/model"
            composer.focus()
            await pilot.press("enter")
            await wait_until(lambda: isinstance(app.screen, PickerModal), pilot)
            picker_text = str(
                app.screen.query_one("#picker-results").render()
            )
            assert "PILIH MODEL" in picker_text
            await pilot.press("escape")
            await wait_until(lambda: not isinstance(app.screen, PickerModal), pilot)
            composer.focus()

            # /mode still reports in the dedicated panel (non-modal command).
            composer.value = "/mode"
            composer.focus()
            await pilot.press("enter")
            await wait_until(
                lambda: app.state.command_panel_open
                and app.state.command_panel_kind == "mode",
                pilot,
            )
            panel_text = str(app.query_one("#command-panel").render())
            assert "Mode" in panel_text
            assert app.query_one("#command-panel-slot").has_class("has-panel")
            await pilot.press("escape")
            await wait_until(lambda: not app.state.command_panel_open, pilot)

            # Invalid model selection is a transient notice, not a transcript card.
            composer.value = "/model 99"
            composer.focus()
            await pilot.press("enter")
            await wait_until(
                lambda: "Model tidak dapat diganti" in app.state.notice_text, pilot
            )
            assert app.state.notice_level == "error"
            assert app.state.command_panel_open is False
            notice = str(app.query_one("#notice-line").render())
            assert "Model tidak dapat diganti" in notice
            transcript = app.query_one("#transcript-pane", RichLog)
            rendered_transcript = "\n".join(
                strip.text for strip in transcript.lines
            )
            assert "Model tidak dapat diganti" not in rendered_transcript

    asyncio.run(run())
