"""Usage report, offline exchange rates and CSV export (FR-14).

The report reads only ``llm_usage_events`` rows whose ``source`` matches the
requested source (``delta_harness`` by default) so telemetry from different
sources is never double counted.  Costs are estimates: telemetry
``cost_usd_est`` wins, otherwise the configured IDR prices are used.  A daily
USD->IDR rate is read from the offline ``exchange_rates`` table.
"""

from __future__ import annotations

import csv
import io
import math
import sqlite3
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path
from typing import Any

from delta_harness.compiler.vault import LocalTokenVault
from delta_harness.ledger import db

__all__ = [
    "CSV_COLUMNS",
    "ModelPricing",
    "SUPPORTED_USAGE_DAYS",
    "UsageReport",
    "UsageRow",
    "UsageTotals",
    "build_usage_report",
    "format_usage_csv",
    "format_usage_report",
    "pricing_from_config",
]

SUPPORTED_USAGE_DAYS = (1, 7, 14, 30)
CSV_COLUMNS = [
    "date",
    "source",
    "provider",
    "model",
    "agent_tier",
    "requests",
    "input_tokens",
    "cached_tokens",
    "output_tokens",
    "cost_usd",
    "cost_idr",
    "usd_idr_rate",
    "rate_date",
    "usage_status",
]


@dataclass(frozen=True)
class ModelPricing:
    currency: str
    price_miss_per_1m: float
    price_hit_per_1m: float
    price_write_per_1m: float
    price_out_per_1m: float
    cache_free: bool = False


def _cache_free_override(
    config: Mapping[str, Any] | None,
    provider: str | None,
    *,
    binding_cfg: Mapping[str, Any] | None = None,
) -> bool:
    """Return True when cache read/write is free for the provider or binding."""
    if isinstance(binding_cfg, Mapping) and binding_cfg.get("cache_free") is True:
        return True
    provider_name = str(provider or "").strip()
    if isinstance(config, Mapping) and provider_name:
        providers = config.get("providers")
        if isinstance(providers, Mapping):
            entry = providers.get(provider_name)
            if isinstance(entry, Mapping) and entry.get("cache_free") is True:
                return True
    return False


@dataclass(frozen=True)
class UsageRow:
    date: str
    source: str
    provider: str
    model: str
    agent_tier: str
    requests: int
    input_tokens: int
    cached_tokens: int
    output_tokens: int
    cost_usd: float | None
    cost_idr: float | None
    usd_idr_rate: float | None
    rate_date: str | None
    usage_status: str


@dataclass(frozen=True)
class UsageTotals:
    requests: int
    input_tokens: int
    cached_tokens: int
    output_tokens: int
    cost_usd: float | None
    cost_idr: float | None


@dataclass(frozen=True)
class UsageReport:
    days: int
    start_date: str
    end_date: str
    rows: tuple[UsageRow, ...]
    totals: UsageTotals
    source: str = "delta_harness"

    def to_dict(self) -> dict[str, Any]:
        return {
            "days": self.days,
            "start_date": self.start_date,
            "end_date": self.end_date,
            "source": self.source,
            "totals": {
                "requests": self.totals.requests,
                "input_tokens": self.totals.input_tokens,
                "cached_tokens": self.totals.cached_tokens,
                "output_tokens": self.totals.output_tokens,
                "cost_usd": self.totals.cost_usd,
                "cost_idr": self.totals.cost_idr,
            },
            "rows": [
                {
                    "date": row.date,
                    "source": row.source,
                    "provider": row.provider,
                    "model": row.model,
                    "agent_tier": row.agent_tier,
                    "requests": row.requests,
                    "input_tokens": row.input_tokens,
                    "cached_tokens": row.cached_tokens,
                    "output_tokens": row.output_tokens,
                    "cost_usd": row.cost_usd,
                    "cost_idr": row.cost_idr,
                    "usd_idr_rate": row.usd_idr_rate,
                    "rate_date": row.rate_date,
                    "usage_status": row.usage_status,
                }
                for row in self.rows
            ],
        }


@dataclass
class _Accumulator:
    requests: int = 0
    input_tokens: int = 0
    cached_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float = 0.0
    cost_idr: float = 0.0
    usd_seen: bool = False
    idr_seen: bool = False
    usd_idr_rate: float | None = None
    rate_date: str | None = None
    usage_status: str = "unknown"

    def add_tokens(self, event: Mapping[str, Any]) -> None:
        self.input_tokens += _as_int(event.get("input_tokens")) or 0
        self.cached_tokens += _as_int(event.get("cached_tokens")) or 0
        self.output_tokens += _as_int(event.get("output_tokens")) or 0

    def add_cost(self, usd: float | None, idr: float | None) -> None:
        if usd is not None:
            self.usd_seen = True
            self.cost_usd += float(usd)
        if idr is not None:
            self.idr_seen = True
            self.cost_idr += float(idr)


def _as_int(value: Any) -> int | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _as_float(value: Any) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        result = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return result if math.isfinite(result) else None


def pricing_from_config(
    config: Mapping[str, Any] | None,
    model_id: str,
    provider: str | None = None,
) -> ModelPricing | None:
    """Resolve a model's configured prices by its id (planner or executor)."""
    if not config:
        return None
    models = config.get("models", {}) or {}
    for role in ("executor", "planner"):
        role_cfg = models.get(role) if isinstance(models, Mapping) else None
        if not isinstance(role_cfg, Mapping):
            continue
        if role_cfg.get("id") != model_id:
            continue
        if provider and role_cfg.get("provider") and role_cfg.get("provider") != provider:
            continue
        if role_cfg.get("price_miss_per_1m") is None:
            continue
        price_miss = _as_float(role_cfg.get("price_miss_per_1m"))
        price_hit = _as_float(role_cfg.get("price_hit_per_1m", 0))
        price_write = _as_float(role_cfg.get("price_write_per_1m", 0))
        price_out = _as_float(role_cfg.get("price_out_per_1m", 0))
        if (
            price_miss is None
            or price_hit is None
            or price_write is None
            or price_out is None
        ):
            continue
        cache_free = _cache_free_override(
            config, provider, binding_cfg=role_cfg
        ) or (
            role_cfg.get("price_cache_read_per_1m") == 0
            and role_cfg.get("price_cache_write_per_1m") == 0
            and "price_cache_read_per_1m" in role_cfg
            and "price_cache_write_per_1m" in role_cfg
        )
        provider_entry: Mapping[str, Any] = {}
        providers_cfg = config.get("providers")
        effective_provider = str(
            provider or role_cfg.get("provider") or ""
        ).strip()
        if (
            isinstance(providers_cfg, Mapping)
            and effective_provider
            and isinstance(providers_cfg.get(effective_provider), Mapping)
        ):
            provider_entry = providers_cfg.get(effective_provider)  # type: ignore[assignment]
        if (
            provider_entry.get("price_cache_read_per_1m") == 0
            and provider_entry.get("price_cache_write_per_1m") == 0
            and "price_cache_read_per_1m" in provider_entry
            and "price_cache_write_per_1m" in provider_entry
        ):
            cache_free = True
        if cache_free:
            price_hit = 0.0
            price_write = 0.0
        else:
            for key, target in (
                ("price_cache_read_per_1m", "hit"),
                ("price_cache_write_per_1m", "write"),
            ):
                override = _as_float(
                    role_cfg.get(key)
                    if role_cfg.get(key) is not None
                    else provider_entry.get(key)
                )
                if override is not None:
                    if target == "hit":
                        price_hit = override
                    else:
                        price_write = override
        return ModelPricing(
            currency=str(role_cfg.get("currency", "IDR") or "IDR"),
            price_miss_per_1m=price_miss,
            price_hit_per_1m=price_hit,
            price_write_per_1m=price_write,
            price_out_per_1m=price_out,
            cache_free=bool(cache_free),
        )
    return None


def _pricing_from_history(
    conn: sqlite3.Connection,
    model_id: str,
    provider: str,
    on_date: str,
    *,
    cache_free: bool = False,
) -> ModelPricing | None:
    row = conn.execute(
        "SELECT currency, price_miss_per_1m, price_hit_per_1m, "
        "price_write_per_1m, price_out_per_1m "
        "FROM model_pricing_history "
        "WHERE model_id = ? AND provider = ? AND effective_from <= ? "
        "ORDER BY effective_from DESC LIMIT 1",
        (model_id, provider, on_date),
    ).fetchone()
    if row is None:
        return None
    price_miss = _as_float(row["price_miss_per_1m"])
    price_hit = _as_float(row["price_hit_per_1m"])
    price_write = _as_float(row["price_write_per_1m"])
    price_out = _as_float(row["price_out_per_1m"])
    if (
        price_miss is None
        or price_hit is None
        or price_write is None
        or price_out is None
    ):
        return None
    if cache_free:
        price_hit = 0.0
        price_write = 0.0
    return ModelPricing(
        currency=str(row["currency"] or "IDR"),
        price_miss_per_1m=price_miss,
        price_hit_per_1m=price_hit,
        price_write_per_1m=price_write,
        price_out_per_1m=price_out,
        cache_free=cache_free,
    )


def _event_cost(
    event: Mapping[str, Any],
    pricing: ModelPricing | None,
    rate: float | None,
) -> tuple[float | None, float | None]:
    telemetry_usd = _as_float(event.get("cost_usd_est"))
    if telemetry_usd is not None:
        idr = telemetry_usd * rate if rate is not None else None
        return telemetry_usd, idr
    if pricing is None:
        return None, None
    input_tokens = _as_int(event.get("input_tokens"))
    output_tokens = _as_int(event.get("output_tokens"))
    if input_tokens is None or output_tokens is None:
        return None, None
    cached = _as_int(event.get("cached_tokens")) or 0
    cache_write = _as_int(event.get("cache_write_tokens")) or 0
    t_miss = max(0, input_tokens - cached - cache_write)
    amount = (
        t_miss * pricing.price_miss_per_1m
        + cached * pricing.price_hit_per_1m
        + cache_write * pricing.price_write_per_1m
        + output_tokens * pricing.price_out_per_1m
    ) / 1_000_000.0
    currency = pricing.currency.upper()
    if currency == "USD":
        return amount, (amount * rate if rate is not None else None)
    if currency == "IDR":
        return (amount / rate if rate not in (None, 0) else None), amount
    return None, None


def _resolve_today(value: date | str | None) -> date:
    if value is None:
        return date.today()
    if isinstance(value, date):
        return value
    return date.fromisoformat(str(value))


def build_usage_report(
    conn: sqlite3.Connection,
    *,
    days: int = 1,
    today: date | str | None = None,
    config: Mapping[str, Any] | None = None,
    source: str = "delta_harness",
) -> UsageReport:
    """Aggregate one source's telemetry for 1, 7, 14 or 30 inclusive days."""
    if int(days) not in SUPPORTED_USAGE_DAYS:
        raise ValueError(
            f"unsupported usage range: {days}; expected one of "
            f"{SUPPORTED_USAGE_DAYS}"
        )
    end = _resolve_today(today)
    start = end - timedelta(days=int(days) - 1)
    events = db.query_usage_events(
        conn,
        start_date=start.isoformat(),
        end_date=end.isoformat(),
        source=source,
    )

    rate_cache: dict[str, tuple[float | None, str | None]] = {}
    pricing_cache: dict[tuple[str, str, str], ModelPricing | None] = {}
    groups: dict[tuple[str, str, str, str, str, str], _Accumulator] = {}
    totals = _Accumulator(requests=0, usage_status="exact")

    for event in events:
        event_date = str(event.get("recorded_date") or "")
        if event_date not in rate_cache:
            stored = db.get_exchange_rate(conn, event_date)
            parsed_rate = (
                _as_float(stored["usd_to_idr"]) if stored is not None else None
            )
            if stored is not None and parsed_rate is not None and parsed_rate > 0:
                rate_cache[event_date] = (
                    parsed_rate,
                    str(stored["rate_date"]),
                )
            else:
                rate_cache[event_date] = (None, None)
        rate, rate_date = rate_cache[event_date]

        provider = str(event.get("provider") or "unknown")
        model_id = str(event.get("model_id") or "unknown")
        pricing_key = (model_id, provider, event_date)
        if pricing_key not in pricing_cache:
            cache_free = _cache_free_override(config, provider)
            pricing_cache[pricing_key] = (
                pricing_from_config(config, model_id, provider)
                or _pricing_from_history(
                    conn, model_id, provider, event_date, cache_free=cache_free
                )
            )
        pricing = pricing_cache[pricing_key]
        cost_usd, cost_idr = _event_cost(event, pricing, rate)

        key = (
            event_date,
            str(event.get("source") or source),
            provider,
            model_id,
            str(event.get("agent_tier") or "unknown"),
            str(event.get("usage_status") or "unknown"),
        )
        acc = groups.get(key)
        if acc is None:
            acc = _Accumulator(
                usd_idr_rate=rate,
                rate_date=rate_date,
                usage_status=key[5],
            )
            groups[key] = acc
        acc.requests += 1
        acc.add_tokens(event)
        acc.add_cost(cost_usd, cost_idr)

        totals.requests += 1
        totals.add_tokens(event)
        totals.add_cost(cost_usd, cost_idr)

    rows = tuple(
        UsageRow(
            date=key[0],
            source=key[1],
            provider=key[2],
            model=key[3],
            agent_tier=key[4],
            requests=acc.requests,
            input_tokens=acc.input_tokens,
            cached_tokens=acc.cached_tokens,
            output_tokens=acc.output_tokens,
            cost_usd=acc.cost_usd if acc.usd_seen else None,
            cost_idr=acc.cost_idr if acc.idr_seen else None,
            usd_idr_rate=acc.usd_idr_rate,
            rate_date=acc.rate_date,
            usage_status=acc.usage_status,
        )
        for key, acc in sorted(groups.items())
    )
    return UsageReport(
        days=int(days),
        start_date=start.isoformat(),
        end_date=end.isoformat(),
        rows=rows,
        totals=UsageTotals(
            requests=totals.requests,
            input_tokens=totals.input_tokens,
            cached_tokens=totals.cached_tokens,
            output_tokens=totals.output_tokens,
            cost_usd=totals.cost_usd if totals.usd_seen else None,
            cost_idr=totals.cost_idr if totals.idr_seen else None,
        ),
        source=source,
    )


def format_cost_value(
    value: float,
    *,
    decimal_sep: str = ".",
    thousands_sep: str = ",",
    normal_decimals: int = 2,
) -> str:
    """Format a cost without collapsing tiny positive values to zero."""
    import math

    numeric = float(value)
    if numeric == 0:
        decimals = normal_decimals
        strip = False
    elif abs(numeric) < 0.01:
        decimals = min(12, max(2, 2 - int(math.floor(math.log10(abs(numeric))))))
        strip = True
    else:
        decimals = normal_decimals
        strip = False
    raw = f"{numeric:,.{decimals}f}"
    if "." in raw:
        integer_part, fraction = raw.rsplit(".", 1)
    else:
        integer_part, fraction = raw, ""
    if strip:
        fraction = fraction.rstrip("0")
        if len(fraction) < 2:
            fraction = fraction.ljust(2, "0")
    sign = "-" if integer_part.startswith("-") else ""
    digits = integer_part.lstrip("-").replace(",", "")
    groups: list[str] = []
    while len(digits) > 3:
        groups.insert(0, digits[-3:])
        digits = digits[:-3]
    groups.insert(0, digits or "0")
    grouped = sign + thousands_sep.join(groups)
    return f"{grouped}{decimal_sep}{fraction}" if fraction else grouped


def _format_cost(value: float | None) -> str:
    if value is None:
        return "tidak diketahui"
    import math

    numeric = float(value)
    if numeric != 0 and abs(numeric) < 0.01:
        decimals = min(12, max(6, 2 - int(math.floor(math.log10(abs(numeric))))))
        raw = f"{numeric:,.{decimals}f}"
        if "." in raw:
            integer_part, fraction = raw.split(".", 1)
            fraction = fraction.rstrip("0")
            if len(fraction) < 2:
                fraction = fraction.ljust(2, "0")
            return f"{integer_part}.{fraction}"
        return raw
    return f"{numeric:,.6f}"


def _format_rate(value: float | None) -> str:
    return "tidak diketahui" if value is None else f"{value:,.2f}"


def _scrub(text: str, vault: LocalTokenVault | None) -> str:
    scrubber = vault if vault is not None else LocalTokenVault()
    return scrubber.scrub(text).text


def format_usage_report(
    report: UsageReport, *, vault: LocalTokenVault | None = None
) -> str:
    """Render a compact text report; every line is an estimate for costs."""
    totals = report.totals
    lines = [
        f"Usage {report.days} hari ({report.start_date} s/d {report.end_date}) "
        f"- sumber: {report.source}",
        f"Total: {totals.requests} request | input {totals.input_tokens} | "
        f"cached {totals.cached_tokens} | output {totals.output_tokens} | "
        f"biaya USD {_format_cost(totals.cost_usd)} | "
        f"IDR {_format_cost(totals.cost_idr)} (estimasi)",
    ]
    if not report.rows:
        lines.append("Tidak ada telemetri pada rentang ini.")
    for row in report.rows:
        lines.append(
            f"{row.date} | {row.source} | {row.provider} | {row.model} | "
            f"{row.agent_tier} | req {row.requests} | in {row.input_tokens} | "
            f"cached {row.cached_tokens} | out {row.output_tokens} | "
            f"USD {_format_cost(row.cost_usd)} | "
            f"IDR {_format_cost(row.cost_idr)} | "
            f"kurs {_format_rate(row.usd_idr_rate)} "
            f"({row.rate_date or 'tidak diketahui'}) | "
            f"status {row.usage_status}"
        )
    return _scrub("\n".join(lines), vault)


def _csv_safe_cell(value: Any) -> Any:
    """Neutralize spreadsheet formula injection for text cells."""
    if not isinstance(value, str) or not value:
        return value
    if value[0] in {"=", "+", "-", "@", "\t", "\r", "\n"}:
        return "'" + value
    return value


def format_usage_csv(
    report: UsageReport, *, vault: LocalTokenVault | None = None
) -> str:
    """Render the PRD CSV columns, preserving unknown values as empty cells."""
    buffer = io.StringIO()
    writer = csv.DictWriter(
        buffer, fieldnames=CSV_COLUMNS, lineterminator="\n"
    )
    writer.writeheader()
    for row in report.rows:
        cells = {
                "date": row.date,
                "source": row.source,
                "provider": row.provider,
                "model": row.model,
                "agent_tier": row.agent_tier,
                "requests": row.requests,
                "input_tokens": row.input_tokens,
                "cached_tokens": row.cached_tokens,
                "output_tokens": row.output_tokens,
                "cost_usd": (
                    "" if row.cost_usd is None else f"{row.cost_usd:.10f}"
                ),
                "cost_idr": (
                    "" if row.cost_idr is None else f"{row.cost_idr:.10f}"
                ),
                "usd_idr_rate": (
                    ""
                    if row.usd_idr_rate is None
                    else f"{row.usd_idr_rate:.6f}"
                ),
                "rate_date": row.rate_date or "",
                "usage_status": row.usage_status,
            }
        writer.writerow(
            {
                key: (_csv_safe_cell(value) if isinstance(value, str) else value)
                for key, value in cells.items()
            }
        )
    return _scrub(buffer.getvalue(), vault)
