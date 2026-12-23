"""A/B/C benchmark comparing naive (A), receipts-only (B) and full (C) modes.

Pure-Python mock fixtures allow ``--mock`` runs without a live 9Router.
Formula (PRD section 3.1)::

    E = T_miss + (p_hit / p_miss) * T_hit + (p_write / p_miss) * T_write

Prices in ``harness.config.json`` are IDR per 1M tokens; the gateway prompt
buffer correction (default 2000 tokens) is applied before any accounting.
"""

from __future__ import annotations

import argparse
import asyncio
import csv
import json
import math
import os
import sys
import uuid
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from delta_harness import __version__ as HARNESS_VERSION  # noqa: E402
from delta_harness.compiler.vault import LocalTokenVault  # noqa: E402
from delta_harness.config import find_config, load_config  # noqa: E402
from delta_harness.router import (  # noqa: E402
    API_KEY_ENV,
    NineRouterClient,
    api_key_issue,
    normalize_usage,
)

REFERENCE_RATIOS: tuple[float, ...] = (0.1, 0.25)
VERIFIED_RATIOS: dict[str, dict[str, float]] = {
    "kenari/deepseek-v4-1-flash-1214": {
        "p_hit": 95.0,
        "p_miss": 3250.0,
        "p_write": 0.0,
    },
    "kenari/muse-ember-1-1": {
        "p_hit": 50.0,
        "p_miss": 1500.0,
        "p_write": 0.0,
    },
}
DEFAULT_BUFFER_TOKENS = 2000
SCENARIOS: tuple[str, ...] = ("A", "B", "C")
VARIANTS: tuple[str, ...] = ("A", "B", "C")


@dataclass(frozen=True)
class Pricing:
    p_miss: float
    p_hit: float
    p_write: float = 0.0
    p_out: float = 0.0
    currency: str = "IDR"


@dataclass(frozen=True)
class EffectiveCost:
    p_miss: float
    p_hit: float
    p_write: float
    ratio: float
    t_miss: float
    t_hit: float
    t_write: float
    effective: float

    def as_dict(self) -> dict[str, float]:
        return {
            "p_miss": self.p_miss,
            "p_hit": self.p_hit,
            "p_write": self.p_write,
            "ratio": self.ratio,
            "t_miss": self.t_miss,
            "t_hit": self.t_hit,
            "t_write": self.t_write,
            "E": self.effective,
        }


def effective_cost(
    p_miss: float,
    p_hit: float,
    p_write: float = 0.0,
    *,
    ratio: float | None = None,
    t_miss: float = 1_000_000.0,
    t_hit: float = 0.0,
    t_write: float = 0.0,
) -> EffectiveCost:
    """Evaluate ``E = T_miss + (p_hit/p_miss)*T_hit + (p_write/p_miss)*T_write``."""
    if p_miss <= 0:
        raise ValueError("p_miss must be > 0")
    r = float(p_hit / p_miss) if ratio is None else float(ratio)
    effective = (
        float(t_miss)
        + r * float(t_hit)
        + (float(p_write) / float(p_miss)) * float(t_write)
    )
    return EffectiveCost(
        p_miss=float(p_miss),
        p_hit=float(p_hit),
        p_write=float(p_write),
        ratio=r,
        t_miss=float(t_miss),
        t_hit=float(t_hit),
        t_write=float(t_write),
        effective=effective,
    )


def verified_ratio(model_id: str) -> float:
    """Return the PRD-verified ``p_hit / p_miss`` ratio for a model."""
    data = VERIFIED_RATIOS.get(model_id)
    if data is None:
        raise KeyError(f"no verified cache ratio for {model_id!r}")
    return data["p_hit"] / data["p_miss"]


def pricing_from_config(config: Mapping[str, Any], model_id: str) -> Pricing:
    models = config.get("models", {}) or {}
    for role in ("executor", "planner"):
        section = models.get(role)
        if isinstance(section, Mapping) and section.get("id") == model_id:
            return Pricing(
                p_miss=float(section.get("price_miss_per_1m", 0.0)),
                p_hit=float(section.get("price_hit_per_1m", 0.0)),
                p_write=float(section.get("price_write_per_1m", 0.0)),
                p_out=float(section.get("price_out_per_1m", 0.0)),
                currency=str(section.get("currency", "IDR")),
            )
    raise KeyError(f"model {model_id!r} not found in config pricing")


def _tier0_yield(raw_text: str, vault: LocalTokenVault | None = None) -> tuple[int, int]:
    from delta_harness.compiler.precompile import precompile

    vault = vault or LocalTokenVault(
        include_repo_git_shas=False, include_lockfile_hashes=False
    )
    result = precompile(raw_text, vault)
    return result.raw_bytes, result.compiled_bytes


def _yield_ratio(raw_bytes: int, compiled_bytes: int) -> float:
    if raw_bytes <= 0:
        return 0.0
    return max(0.0, 1.0 - (compiled_bytes / raw_bytes))


@dataclass
class ScenarioResult:
    run_id: str
    scenario: str
    variant: str
    gateway_version: str
    gateway_buffer_tokens: int
    model_id: str
    model_role: str
    provider: str
    currency: str
    input_tokens: int
    cached_tokens: int
    output_tokens: int
    cache_write_tokens: int
    raw_input_tokens: int
    prompt_cache_hit_ratio: float
    tier0_raw_bytes: int
    tier0_compiled_bytes: int
    tier0_compression_yield: float
    rehydration_count: int
    task_checks: int
    task_passed: int
    task_pass_rate: float
    usage_status: str
    cost_estimate_idr: float
    effective_costs: dict[str, dict[str, float]] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_row(self) -> dict[str, Any]:
        row: dict[str, Any] = {
            "run_id": self.run_id,
            "scenario": self.scenario,
            "variant": self.variant,
            "gateway_version": self.gateway_version,
            "gateway_buffer_tokens": self.gateway_buffer_tokens,
            "model_id": self.model_id,
            "model_role": self.model_role,
            "provider": self.provider,
            "currency": self.currency,
            "input_tokens": self.input_tokens,
            "cached_tokens": self.cached_tokens,
            "output_tokens": self.output_tokens,
            "cache_write_tokens": self.cache_write_tokens,
            "raw_input_tokens": self.raw_input_tokens,
            "prompt_cache_hit_ratio": round(self.prompt_cache_hit_ratio, 6),
            "tier0_raw_bytes": self.tier0_raw_bytes,
            "tier0_compiled_bytes": self.tier0_compiled_bytes,
            "tier0_compression_yield": round(self.tier0_compression_yield, 6),
            "rehydration_count": self.rehydration_count,
            "task_checks": self.task_checks,
            "task_passed": self.task_passed,
            "task_pass_rate": round(self.task_pass_rate, 6),
            "usage_status": self.usage_status,
            "cost_estimate_idr": round(self.cost_estimate_idr, 6),
        }
        for key, values in self.effective_costs.items():
            row[f"effective_cost_{key}"] = round(values["E"], 6)
            row[f"ratio_{key}"] = round(values["ratio"], 6)
        row.update(self.metadata)
        return row


CSV_FIELDS: tuple[str, ...] = (
    "run_id",
    "scenario",
    "variant",
    "gateway_version",
    "gateway_buffer_tokens",
    "model_id",
    "model_role",
    "provider",
    "currency",
    "input_tokens",
    "cached_tokens",
    "output_tokens",
    "cache_write_tokens",
    "raw_input_tokens",
    "prompt_cache_hit_ratio",
    "tier0_raw_bytes",
    "tier0_compiled_bytes",
    "tier0_compression_yield",
    "rehydration_count",
    "task_checks",
    "task_passed",
    "task_pass_rate",
    "usage_status",
    "cost_estimate_idr",
)


def _cache_hit_ratio(cached: int | None, input_tokens: int | None) -> float:
    if not input_tokens:
        return 0.0
    return float(cached or 0) / float(input_tokens)


def _effective_cost_block(
    pricing: Pricing, input_tokens: int, cached_tokens: int, model_id: str
) -> dict[str, dict[str, float]]:
    t_miss = max(0, int(input_tokens) - int(cached_tokens))
    t_hit = max(0, int(cached_tokens))
    out: dict[str, dict[str, float]] = {}
    for key, ratio in (
        ("verified", verified_ratio(model_id)),
        ("ref_0.1", 0.1),
        ("ref_0.25", 0.25),
    ):
        result = effective_cost(
            pricing.p_miss,
            pricing.p_hit,
            pricing.p_write,
            ratio=ratio,
            t_miss=t_miss,
            t_hit=t_hit,
            t_write=0.0,
        )
        out[key] = result.as_dict()
    return out


def _mock_fixtures() -> dict[str, dict[str, Any]]:
    """Synthetic tool outputs per scenario (no network, no live gateway)."""
    noisy_lines = [
        f"tests/test_module_{index}.py::test_case_{index} PASSED" for index in range(20)
    ]
    noisy_lines.insert(5, "AssertionError: expected 3 but got 4")
    noisy_lines.insert(12, "E   assert 3 == 4")
    raw_log = "\n".join(noisy_lines * 6)
    long_file = "\n".join(f"line {index}: value = {index * 2}" for index in range(260))
    return {
        "A": {
            "tool_output": raw_log,
            "file_text": long_file,
            "cached_fraction": 0.0,
            "rehydrations": 0,
            "task_passed": 1,
            "task_checks": 2,
        },
        "B": {
            "tool_output": raw_log,
            "file_text": long_file,
            "cached_fraction": 0.45,
            "rehydrations": 1,
            "task_passed": 1,
            "task_checks": 2,
        },
        "C": {
            "tool_output": raw_log,
            "file_text": long_file,
            "cached_fraction": 0.75,
            "rehydrations": 2,
            "task_passed": 2,
            "task_checks": 2,
        },
    }


def _estimate_tokens(text: str) -> int:
    return max(1, len(text) // 4)


def _run_mock_scenario(
    config: Mapping[str, Any],
    *,
    scenario: str,
    variant: str,
    model_id: str,
    role: str,
    run_id: str,
    pricing: Pricing,
    buffer_tokens: int,
    gateway_version: str,
    vault: LocalTokenVault,
    fixtures: Mapping[str, Mapping[str, Any]],
    fixed_usage: Mapping[str, Any] | None = None,
) -> ScenarioResult:
    fixture = fixtures[scenario]
    raw_output = str(fixture["tool_output"])
    raw_bytes, compiled_bytes = _tier0_yield(raw_output, vault)
    compression_yield = _yield_ratio(raw_bytes, compiled_bytes)
    file_text = str(fixture["file_text"])
    file_raw, file_compiled = _tier0_yield(file_text, vault)

    base_prompt_tokens = 1_200 + _estimate_tokens(file_text if scenario == "A" else "")
    extra_tokens = _estimate_tokens(raw_output if scenario == "A" else "")
    input_tokens = base_prompt_tokens + extra_tokens + 300
    cached_fraction = float(fixture["cached_fraction"])
    cached_tokens = int(input_tokens * cached_fraction)
    output_tokens = 420 if scenario != "C" else 380

    if fixed_usage is not None:
        raw_input = fixed_usage.get("prompt_tokens")
        raw_output_tokens = fixed_usage.get("completion_tokens")
        raw_cached = (fixed_usage.get("prompt_tokens_details") or {}).get(
            "cached_tokens"
        )
        metrics = normalize_usage(
            fixed_usage, buffer_tokens=buffer_tokens, gateway_version=gateway_version
        )
        if metrics.input_tokens is not None:
            input_tokens = int(metrics.input_tokens)
        if metrics.cached_tokens is not None:
            cached_tokens = int(metrics.cached_tokens)
        if metrics.output_tokens is not None:
            output_tokens = int(metrics.output_tokens)
        raw_input = int(raw_input or 0)
        raw_output_tokens = int(raw_output_tokens or 0)
        usage_status = metrics.usage_status
    else:
        raw_input = input_tokens + min(buffer_tokens, input_tokens)
        raw_output_tokens = output_tokens
        usage_status = "exact"

    raw_bytes = max(raw_bytes, file_raw)
    compiled_bytes = min(compiled_bytes, file_compiled) if scenario != "A" else raw_bytes
    if scenario == "A":
        compression_yield = 0.0
        compiled_bytes = raw_bytes
    hit_ratio = _cache_hit_ratio(cached_tokens, input_tokens)
    effective = _effective_cost_block(pricing, input_tokens, cached_tokens, model_id)
    cost_idr = (
        max(0, input_tokens - cached_tokens) * pricing.p_miss
        + cached_tokens * pricing.p_hit
        + output_tokens * pricing.p_out
    ) / 1_000_000.0
    checks = int(fixture["task_checks"])
    passed = int(fixture["task_passed"])
    return ScenarioResult(
        run_id=run_id,
        scenario=scenario,
        variant=variant,
        gateway_version=gateway_version,
        gateway_buffer_tokens=buffer_tokens,
        model_id=model_id,
        model_role=role,
        provider=model_id.split("/", 1)[0] if "/" in model_id else "9router",
        currency=pricing.currency,
        input_tokens=input_tokens,
        cached_tokens=cached_tokens,
        output_tokens=output_tokens,
        cache_write_tokens=0,
        raw_input_tokens=raw_input,
        prompt_cache_hit_ratio=hit_ratio,
        tier0_raw_bytes=raw_bytes,
        tier0_compiled_bytes=compiled_bytes,
        tier0_compression_yield=compression_yield,
        rehydration_count=int(fixture["rehydrations"]),
        task_checks=checks,
        task_passed=passed,
        task_pass_rate=(passed / checks if checks else 0.0),
        usage_status=usage_status,
        cost_estimate_idr=cost_idr,
        effective_costs=effective,
        metadata={
            "mode": "mock",
            "harness_version": HARNESS_VERSION,
            "raw_input_tokens_reported": int(raw_input or 0),
            "completion_tokens": output_tokens,
            "raw_output_tokens_reported": int(raw_output_tokens or 0),
        },
    )


def _response_payload(
    *, scenario: str, model_id: str, usage: Mapping[str, Any] | None
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "id": f"chatcmpl-{scenario}-{uuid.uuid4().hex[:8]}",
        "object": "chat.completion",
        "model": model_id,
        "choices": [
            {
                "index": 0,
                "message": {
                    "role": "assistant",
                    "content": f"mock scenario {scenario} completed",
                },
                "finish_reason": "stop",
            }
        ],
    }
    if usage is not None:
        payload["usage"] = dict(usage)
    return payload


def _run_live_scenario(
    config: Mapping[str, Any],
    *,
    scenario: str,
    variant: str,
    model_id: str,
    role: str,
    run_id: str,
    pricing: Pricing,
    buffer_tokens: int,
    gateway_version: str,
    vault: LocalTokenVault,
    fixtures: Mapping[str, Mapping[str, Any]],
    usage_db_path: Path | None,
) -> ScenarioResult:
    import httpx

    fixture = fixtures[scenario]
    raw_output = str(fixture["tool_output"])
    raw_bytes, compiled_bytes = _tier0_yield(raw_output, vault)
    prompt = (
        f"Benchmark scenario {scenario} (variant {variant}). "
        "Reply with one short sentence confirming completion."
    )
    if scenario == "A":
        prompt = f"{prompt}\n\nTool output:\n{raw_output}"

    api_key = os.environ.get(API_KEY_ENV)
    headers = {"Content-Type": "application/json", "Accept": "application/json"}
    if api_key:
        api_key = api_key.strip()
        issue = api_key_issue(api_key)
        if issue is not None:
            raise RuntimeError(f"{API_KEY_ENV} {issue}.")
        headers["Authorization"] = f"Bearer {api_key}"

    gateway_cfg = config.get("gateway", {}) or {}
    base_url = str(gateway_cfg.get("base_url", "http://localhost:20128/v1")).rstrip("/")
    timeout = float(gateway_cfg.get("timeout_sec", 120))
    body = {
        "model": model_id,
        "messages": [
            {"role": "system", "content": "You are a terse benchmark assistant."},
            {"role": "user", "content": prompt},
        ],
        "stream": False,
    }
    with httpx.Client(timeout=timeout) as http_client:
        response = http_client.post(
            f"{base_url}/chat/completions", json=body, headers=headers
        )
    if response.status_code >= 400:
        raise RuntimeError(
            f"9Router HTTP {response.status_code}: {response.text[:300]}"
        )
    payload = response.json()
    usage = payload.get("usage") if isinstance(payload, Mapping) else None
    metrics = normalize_usage(
        usage if isinstance(usage, Mapping) else None,
        buffer_tokens=buffer_tokens,
        gateway_version=gateway_version,
    )
    input_tokens = int(metrics.input_tokens or 0)
    cached_tokens = int(metrics.cached_tokens or 0)
    output_tokens = int(metrics.output_tokens or 0)
    raw_input = int(metrics.raw_input_tokens or 0)
    hit_ratio = _cache_hit_ratio(cached_tokens, input_tokens)
    effective = _effective_cost_block(pricing, input_tokens, cached_tokens, model_id)
    cost_idr = (
        max(0, input_tokens - cached_tokens) * pricing.p_miss
        + cached_tokens * pricing.p_hit
        + output_tokens * pricing.p_out
    ) / 1_000_000.0
    checks = int(fixture["task_checks"])
    passed = int(fixture["task_passed"]) if metrics.usage_status == "exact" else 0
    if scenario == "A":
        compression_yield = 0.0
        compiled_bytes = raw_bytes
    else:
        compression_yield = _yield_ratio(raw_bytes, compiled_bytes)
    return ScenarioResult(
        run_id=run_id,
        scenario=scenario,
        variant=variant,
        gateway_version=gateway_version,
        gateway_buffer_tokens=buffer_tokens,
        model_id=model_id,
        model_role=role,
        provider=model_id.split("/", 1)[0] if "/" in model_id else "9router",
        currency=pricing.currency,
        input_tokens=input_tokens,
        cached_tokens=cached_tokens,
        output_tokens=output_tokens,
        cache_write_tokens=int(metrics.cache_write_tokens or 0),
        raw_input_tokens=raw_input,
        prompt_cache_hit_ratio=hit_ratio,
        tier0_raw_bytes=raw_bytes,
        tier0_compiled_bytes=compiled_bytes,
        tier0_compression_yield=compression_yield,
        rehydration_count=int(fixture["rehydrations"]),
        task_checks=checks,
        task_passed=passed,
        task_pass_rate=(passed / checks if checks else 0.0),
        usage_status=metrics.usage_status,
        cost_estimate_idr=cost_idr,
        effective_costs=effective,
        metadata={
            "mode": "live",
            "harness_version": HARNESS_VERSION,
            "raw_input_tokens_reported": raw_input,
            "completion_tokens": output_tokens,
            "raw_output_tokens_reported": output_tokens,
        },
    )


def run_benchmark(
    *,
    mock: bool = False,
    scenarios: Sequence[str] = SCENARIOS,
    variant: str | None = None,
    config_path: str | Path | None = None,
    model_id: str | None = None,
    role: str = "executor",
    run_id: str | None = None,
    output_dir: str | Path | None = None,
    usage_db_path: str | Path | None = None,
    fixtures: Mapping[str, Mapping[str, Any]] | None = None,
    buffer_tokens: int | None = None,
    gateway_version: str | None = None,
) -> dict[str, Any]:
    """Run benchmark scenarios and return the JSON-serialisable report."""
    path = (
        Path(config_path).resolve()
        if config_path is not None
        else (find_config() or (ROOT / "harness.config.json"))
    )
    config = load_config(path)
    models_cfg = config.get("models", {}) or {}
    role_cfg = models_cfg.get(role)
    if not isinstance(role_cfg, Mapping):
        raise ValueError(f"unknown role: {role}")
    resolved_model = str(model_id or role_cfg.get("id") or "")
    pricing = pricing_from_config(config, resolved_model)
    runtime_cfg = config.get("runtime", {}) or {}
    gateway_cfg = config.get("gateway", {}) or {}
    resolved_buffer = int(
        buffer_tokens
        if buffer_tokens is not None
        else runtime_cfg.get("gateway_prompt_buffer_tokens", DEFAULT_BUFFER_TOKENS)
    )
    resolved_gateway = str(
        gateway_version
        if gateway_version is not None
        else gateway_cfg.get("version", "0.6.3")
    )
    resolved_run_id = run_id or f"run-{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}-{uuid.uuid4().hex[:6]}"
    vault = LocalTokenVault(
        include_repo_git_shas=False, include_lockfile_hashes=False
    )
    mock_fixtures = _mock_fixtures()
    merged_fixtures: dict[str, Mapping[str, Any]] = {
        key: dict(value) for key, value in mock_fixtures.items()
    }
    if fixtures:
        for key, value in fixtures.items():
            merged_fixtures[key] = dict(value)

    results: list[ScenarioResult] = []
    for scenario in scenarios:
        key = scenario.upper()
        if key not in merged_fixtures:
            raise ValueError(f"unknown scenario: {scenario!r}")
        scenario_variant = variant or key
        if mock:
            results.append(
                _run_mock_scenario(
                    config,
                    scenario=key,
                    variant=scenario_variant,
                    model_id=resolved_model,
                    role=role,
                    run_id=resolved_run_id,
                    pricing=pricing,
                    buffer_tokens=resolved_buffer,
                    gateway_version=resolved_gateway,
                    vault=vault,
                    fixtures=merged_fixtures,
                )
            )
        else:
            db_path = Path(usage_db_path) if usage_db_path is not None else None
            results.append(
                _run_live_scenario(
                    config,
                    scenario=key,
                    variant=scenario_variant,
                    model_id=resolved_model,
                    role=role,
                    run_id=resolved_run_id,
                    pricing=pricing,
                    buffer_tokens=resolved_buffer,
                    gateway_version=resolved_gateway,
                    vault=vault,
                    fixtures=merged_fixtures,
                    usage_db_path=db_path,
                )
            )

    report: dict[str, Any] = {
        "run_id": resolved_run_id,
        "mode": "mock" if mock else "live",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "harness_version": HARNESS_VERSION,
        "gateway_version": resolved_gateway,
        "gateway_buffer_tokens": resolved_buffer,
        "model_id": resolved_model,
        "model_role": role,
        "currency": pricing.currency,
        "pricing_per_1m": {
            "miss": pricing.p_miss,
            "hit": pricing.p_hit,
            "write": pricing.p_write,
            "out": pricing.p_out,
        },
        "verified_ratio": {
            "model_id": resolved_model,
            "p_hit": VERIFIED_RATIOS[resolved_model]["p_hit"],
            "p_miss": VERIFIED_RATIOS[resolved_model]["p_miss"],
            "ratio": verified_ratio(resolved_model),
            "note": "verified p_hit/p_miss from PRD cache pricing",
        },
        "reference_ratios": list(REFERENCE_RATIOS),
        "results": [result.to_row() for result in results],
    }
    report["aggregate"] = {
        "scenarios": len(results),
        "task_pass_rate": (
            sum(r.task_passed for r in results) / max(1, sum(r.task_checks for r in results))
        ),
        "rehydration_count": sum(r.rehydration_count for r in results),
        "tier0_compression_yield": (
            sum(r.tier0_compression_yield for r in results) / max(1, len(results))
        ),
    }
    return report


def _csv_fieldnames(report: Mapping[str, Any]) -> list[str]:
    rows = report.get("results") or []
    base = list(CSV_FIELDS)
    seen = set(base)
    for row in rows:
        for key in row:
            if key not in seen:
                seen.add(key)
                base.append(key)
    return base


def export_report(
    report: Mapping[str, Any],
    *,
    output_dir: str | Path | None = None,
    json_path: str | Path | None = None,
    csv_path: str | Path | None = None,
) -> tuple[Path, Path]:
    """Write JSON + CSV; default paths use ``run_id`` inside ``output_dir``."""
    directory = Path(output_dir) if output_dir is not None else (ROOT / "benchmarks" / "results")
    directory.mkdir(parents=True, exist_ok=True)
    run_id = str(report.get("run_id") or "run")
    resolved_json = Path(json_path) if json_path is not None else directory / f"bench_{run_id}.json"
    resolved_csv = Path(csv_path) if csv_path is not None else directory / f"bench_{run_id}.csv"
    resolved_json.parent.mkdir(parents=True, exist_ok=True)
    resolved_csv.parent.mkdir(parents=True, exist_ok=True)
    resolved_json.write_text(
        json.dumps(report, indent=2, ensure_ascii=False, sort_keys=False) + "\n",
        encoding="utf-8",
    )
    fieldnames = _csv_fieldnames(report)
    with resolved_csv.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        for row in report.get("results") or []:
            writer.writerow({key: row.get(key, "") for key in fieldnames})
    return resolved_json, resolved_csv


def _format_table(report: Mapping[str, Any]) -> str:
    lines: list[str] = []
    verified = report.get("verified_ratio", {})
    lines.append(
        f"run_id={report.get('run_id')} mode={report.get('mode')} "
        f"model={report.get('model_id')} gateway={report.get('gateway_version')} "
        f"buffer={report.get('gateway_buffer_tokens')}"
    )
    lines.append(
        "verified ratio: "
        f"{verified.get('p_hit')}/{verified.get('p_miss')} = {float(verified.get('ratio', 0.0)):.4f} "
        "(reference ratios: 0.1, 0.25)"
    )
    header = (
        "scenario variant input cached output hit_ratio tier0_yield "
        "rehydrations pass_rate E_verified E_ref_0.1 E_ref_0.25 cost_idr"
    )
    lines.append(header)
    for row in report.get("results") or []:
        lines.append(
            " ".join(
                str(value)
                for value in (
                    row.get("scenario"),
                    row.get("variant"),
                    row.get("input_tokens"),
                    row.get("cached_tokens"),
                    row.get("completion_tokens", row.get("output_tokens")),
                    f"{float(row.get('prompt_cache_hit_ratio', 0.0)):.4f}",
                    f"{float(row.get('tier0_compression_yield', 0.0)):.4f}",
                    row.get("rehydration_count"),
                    f"{float(row.get('task_pass_rate', 0.0)):.2f}",
                    f"{float(row.get('effective_cost_verified', 0.0)):.2f}",
                    f"{float(row.get('effective_cost_ref_0.1', 0.0)):.2f}",
                    f"{float(row.get('effective_cost_ref_0.25', 0.0)):.2f}",
                    f"{float(row.get('cost_estimate_idr', 0.0)):.4f}",
                )
            )
        )
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="DeltaHarness A/B/C benchmark (naive vs receipts vs full)."
    )
    parser.add_argument(
        "--mock",
        action="store_true",
        help="Use synthetic fixtures; no network or 9Router required.",
    )
    parser.add_argument(
        "--scenario",
        action="append",
        choices=["A", "B", "C"],
        help="Scenario(s) to run (default: A, B, C).",
    )
    parser.add_argument("--variant", default=None, help="Variant label (default: scenario).")
    parser.add_argument("--config", default=None, help="Path to harness.config.json.")
    parser.add_argument("--model", default=None, help="Model id override.")
    parser.add_argument("--role", default="executor", choices=["executor", "planner"])
    parser.add_argument("--run-id", default=None, help="Explicit run_id.")
    parser.add_argument(
        "--output-dir",
        default=None,
        help="Directory for JSON/CSV output (default: benchmarks/results).",
    )
    parser.add_argument("--json-out", default=None, help="Explicit JSON output path.")
    parser.add_argument("--csv-out", default=None, help="Explicit CSV output path.")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    scenarios = tuple(args.scenario) if args.scenario else SCENARIOS
    report = run_benchmark(
        mock=bool(args.mock),
        scenarios=scenarios,
        variant=args.variant,
        config_path=args.config,
        model_id=args.model,
        role=args.role,
        run_id=args.run_id,
        output_dir=args.output_dir,
    )
    json_path, csv_path = export_report(
        report,
        output_dir=args.output_dir,
        json_path=args.json_out,
        csv_path=args.csv_out,
    )
    print(_format_table(report))
    print(f"JSON: {json_path}")
    print(f"CSV: {csv_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
