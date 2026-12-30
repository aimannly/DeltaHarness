"""v0.5 network allowlist + DNS pinning tests for websearch/webfetch."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import httpcore
import httpx
import pytest

from delta_harness.config import ConfigError, load_config
from delta_harness.providers import (
    host_matches_allowlist,
    normalize_allowlist_entries,
    web_network_allowlist,
)
from delta_harness.tools import ToolConfirmationDenied, ToolError, webfetch, websearch
from delta_harness.tools import web as web_module

CONFIG_PATH = Path(__file__).resolve().parent / "fixtures" / "harness.config.json"


def _config() -> dict[str, Any]:
    return load_config(CONFIG_PATH)


def _yes(_prompt: str) -> bool:
    return True


def test_allowlist_helpers_normalize_wildcards_and_reject_unsafe_entries() -> None:
    assert host_matches_allowlist("example.com", ["example.com"])
    assert host_matches_allowlist("EXAMPLE.COM.", ["example.com"])
    assert host_matches_allowlist("api.example.com", ["*.example.com"])
    assert host_matches_allowlist("example.com", ["*.example.com"])
    assert not host_matches_allowlist("notexample.com", ["*.example.com"])
    assert not host_matches_allowlist("evil.example.com", ["example.com"])
    assert normalize_allowlist_entries(["Example.COM", "*.Example.com", "example.com"]) == [
        "example.com",
        "*.example.com",
    ]
    for bad in ("*", "https://example.com", "example.com/path", "exa mple.com", "a.*.com"):
        with pytest.raises(ConfigError):
            normalize_allowlist_entries([bad])

    cfg = {
        "tools": {
            "network_allowlist": ["global.example"],
            "web": {"allowlist": ["*.web.example"], "network_allowlist": ["web2.example"]},
            "webfetch": {"allowlist": ["fetch.example"]},
            "websearch": {"network_allowlist": ["search.example"]},
        },
        "runtime": {"network_allowlist": ["runtime.example"]},
    }
    assert web_network_allowlist(cfg, tool="webfetch") == [
        "*.web.example",
        "web2.example",
        "global.example",
        "fetch.example",
        "runtime.example",
    ]
    assert "search.example" in web_network_allowlist(cfg, tool="websearch")
    assert web_network_allowlist({}, tool="webfetch") == []


def test_config_validation_accepts_and_rejects_web_allowlist(tmp_path: Path) -> None:
    cfg = _config()
    cfg["tools"] = {
        "network_allowlist": ["example.com"],
        "web": {"allowlist": ["*.example.org"]},
        "websearch": {"allowlist": ["search.example"]},
    }
    path = tmp_path / "cfg.json"
    path.write_text(json.dumps(cfg), encoding="utf-8")
    loaded = load_config(path)
    assert web_network_allowlist(loaded, tool="websearch")

    for bad in (["*"], ["https://example.com"], ["bad host"]):
        cfg_bad = _config()
        cfg_bad["tools"] = {"webfetch": {"allowlist": bad}}
        path.write_text(json.dumps(cfg_bad), encoding="utf-8")
        with pytest.raises(ConfigError):
            load_config(path)

    cfg_bad = _config()
    cfg_bad["runtime"] = {**(cfg_bad.get("runtime") or {}), "network_allowlist": ["*"]}
    path.write_text(json.dumps(cfg_bad), encoding="utf-8")
    with pytest.raises(ConfigError):
        load_config(path)


def test_allowlist_denies_before_dns_http_and_preserves_confirm_first() -> None:
    events: list[str] = []

    def resolver(host: str, port: int) -> list[str]:
        events.append(f"dns:{host}")
        return ["93.184.216.34"]

    def handler(request: httpx.Request) -> httpx.Response:
        events.append(f"http:{request.url}")
        return httpx.Response(200, headers={"content-type": "text/plain"}, text="ok")

    transport = httpx.MockTransport(handler)
    cfg = {"tools": {"web": {"allowlist": ["allowed.example"]}}}

    def confirm(prompt: str) -> bool:
        events.append(f"confirm:{prompt.splitlines()[0]}")
        return True

    with pytest.raises(ToolError) as excinfo:
        webfetch(
            "https://blocked.example/page",
            resolver=resolver,
            transport=transport,
            confirm_fn=confirm,
            config=cfg,
        )
    assert excinfo.value.code == "url_not_allowed"
    assert events[0].startswith("confirm:Web fetch requires manual confirmation")
    assert not any(item.startswith(("dns:", "http:")) for item in events)

    events.clear()
    with pytest.raises(ToolError) as excinfo:
        websearch(
            "q",
            endpoint="https://blocked.example/html",
            resolver=resolver,
            transport=transport,
            confirm_fn=confirm,
            config=cfg,
        )
    assert excinfo.value.code == "url_not_allowed"
    assert events and events[0].startswith("confirm:Web search requires manual confirmation")
    assert not any(item.startswith(("dns:", "http:")) for item in events)

    # Manual denial still short-circuits before allowlist/DNS/HTTP.
    events.clear()

    def deny(prompt: str) -> bool:
        events.append("deny")
        return False

    with pytest.raises(ToolConfirmationDenied):
        webfetch(
            "https://blocked.example/page",
            resolver=resolver,
            transport=transport,
            confirm_fn=deny,
            config=cfg,
        )
    assert events == ["deny"]


def test_wildcard_allowlist_permits_exact_and_subdomain() -> None:
    calls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(str(request.url))
        return httpx.Response(
            200, headers={"content-type": "text/plain"}, text=f"ok {request.url.host}"
        )

    def resolver(host: str, port: int) -> list[str]:
        return ["93.184.216.34"]

    cfg = {"tools": {"webfetch": {"allowlist": ["*.example.com"]}}}
    result = webfetch(
        "https://docs.example.com/page",
        resolver=resolver,
        transport=httpx.MockTransport(handler),
        confirm_fn=_yes,
        config=cfg,
    )
    assert "ok docs.example.com" in result
    result2 = webfetch(
        "https://example.com/root",
        resolver=resolver,
        transport=httpx.MockTransport(handler),
        confirm_fn=_yes,
        config=cfg,
    )
    assert "ok example.com" in result2
    assert len(calls) == 2


def test_redirect_to_disallowed_host_rejected_and_resolver_called_once_per_hop() -> None:
    dns_calls: list[tuple[str, int]] = []
    http_calls: list[str] = []

    def resolver(host: str, port: int) -> list[str]:
        dns_calls.append((host, port))
        if len(dns_calls) == 1:
            # Simulate DNS rebinding returning a different private address on a
            # second lookup; the tool must only look it up once per hop.
            return ["93.184.216.34"]
        return ["127.0.0.1"]

    def redirecting(request: httpx.Request) -> httpx.Response:
        http_calls.append(str(request.url))
        if request.url.host == "allowed.example":
            return httpx.Response(302, headers={"location": "https://disallowed.example/x"})
        return httpx.Response(200, headers={"content-type": "text/plain"}, text="nope")

    cfg = {"tools": {"webfetch": {"allowlist": ["allowed.example"]}}}
    with pytest.raises(ToolError) as excinfo:
        webfetch(
            "https://allowed.example/start",
            resolver=resolver,
            transport=httpx.MockTransport(redirecting),
            confirm_fn=_yes,
            config=cfg,
        )
    assert excinfo.value.code == "url_not_allowed"
    assert http_calls == ["https://allowed.example/start"]
    assert dns_calls == [("allowed.example", 443)]

    # Redirect between allowlisted hosts resolves each hop exactly once.
    dns_calls.clear()
    http_calls.clear()

    def rebinding(request: httpx.Request) -> httpx.Response:
        http_calls.append(str(request.url))
        if request.url.host == "a.example.com":
            return httpx.Response(301, headers={"location": "https://b.example.com/final"})
        return httpx.Response(200, headers={"content-type": "text/plain"}, text="done")

    # Second lookup returns private, proving the redirect hop was validated and
    # rejected before contacting it.
    with pytest.raises(ToolError) as excinfo:
        webfetch(
            "https://a.example.com/start",
            resolver=resolver,
            transport=httpx.MockTransport(rebinding),
            confirm_fn=_yes,
            config={"tools": {"network_allowlist": ["*.example.com"]}},
        )
    assert excinfo.value.code == "url_not_allowed"
    assert http_calls == ["https://a.example.com/start"]
    assert [host for host, _ in dns_calls] == ["a.example.com", "b.example.com"]


def test_mixed_public_and_private_dns_answers_are_rejected() -> None:
    calls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:  # pragma: no cover
        calls.append(str(request.url))
        return httpx.Response(200, text="should not run")

    with pytest.raises(ToolError) as excinfo:
        webfetch(
            "https://mixed.example/page",
            resolver=lambda host, port: ["93.184.216.34", "10.0.0.5"],
            transport=httpx.MockTransport(handler),
            confirm_fn=_yes,
        )
    assert excinfo.value.code == "url_not_allowed"
    assert calls == []


def test_direct_public_ip_literal_needs_no_dns_and_allowlist_matches_ip() -> None:
    dns_calls: list[str] = []

    def resolver(host: str, port: int) -> list[str]:  # pragma: no cover
        dns_calls.append(host)
        return ["93.184.216.34"]

    validated, addresses = web_module._resolve_validated_addresses(
        "https://93.184.216.34/page", resolver=resolver
    )
    assert validated == "https://93.184.216.34/page"
    assert addresses == ("93.184.216.34",)
    assert dns_calls == []
    assert web_module.validate_web_allowlist(
        "https://93.184.216.34/page",
        {"tools": {"webfetch": {"allowlist": ["93.184.216.34"]}}},
        tool="webfetch",
    ) == ["93.184.216.34"]
    with pytest.raises(ToolError):
        web_module.validate_web_allowlist(
            "https://93.184.216.34/page",
            {"tools": {"webfetch": {"allowlist": ["example.com"]}}},
            tool="webfetch",
        )


def test_pinned_network_backend_connects_to_validated_ip_not_hostname(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    connected: list[tuple[str, int]] = []

    def fake_connect(
        self: Any,
        host: str,
        port: int,
        timeout: float | None = None,
        local_address: str | None = None,
        socket_options: Any = None,
    ) -> object:
        connected.append((host, port))
        return object()

    monkeypatch.setattr(httpcore.SyncBackend, "connect_tcp", fake_connect)
    backend = web_module._PinnedNetworkBackend(
        {"example.com": ("93.184.216.34", "93.184.216.35")}
    )
    backend.connect_tcp("example.com", 443)
    assert connected == [("93.184.216.34", 443)]
    assert backend.connected == [("example.com", "93.184.216.34", 443)]

    with pytest.raises(httpcore.ConnectError):
        backend.connect_tcp("other.example", 443)
    private_backend = web_module._PinnedNetworkBackend({"example.com": ("127.0.0.1",)})
    with pytest.raises(httpcore.ConnectError):
        private_backend.connect_tcp("example.com", 443)
    with pytest.raises(httpcore.ConnectError):
        backend.connect_unix_socket("/tmp/socket")
    assert connected == [("93.184.216.34", 443)]
