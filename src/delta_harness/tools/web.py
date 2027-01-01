"""Read-only web tools: websearch and webfetch with bounded, scrubbed output.

Both tools always require explicit manual confirmation *before* any DNS or HTTP
activity.  In addition to the SSRF guard (public IP literals only, DNS results
validated as public) the connection itself is pinned to the validated IP:

* ``validate_web_url`` resolves the host once, rejects any non-public answer,
  and returns the validated URL.
* ``_PinnedTransport`` builds an ``httpx`` sync transport whose ``httpcore``
  network backend opens TCP to one of the already validated addresses while
  keeping the original hostname for the HTTP ``Host`` header and TLS SNI/cert
  verification.  The OS resolver is never consulted again for that request,
  closing the DNS-rebinding window between validation and connect.
* An optional network allowlist (``tools.web.allowlist`` /
  ``tools.network_allowlist`` / ``runtime.network_allowlist`` or per-tool
  ``tools.websearch.allowlist`` / ``tools.webfetch.allowlist``) restricts which
  hosts may be contacted at all.  It never weakens manual confirmation.
"""

from __future__ import annotations

import html as html_lib
import ipaddress
import re
import socket
import sqlite3
from collections.abc import Callable, Iterable, Mapping, Sequence
from contextlib import contextmanager
from html.parser import HTMLParser
from typing import Any, Iterator
from urllib.parse import parse_qs, parse_qsl, unquote, urlencode, urljoin, urlparse, urlsplit, urlunsplit

import httpcore
import httpx

from delta_harness.compiler.vault import LocalTokenVault
from delta_harness.providers import host_matches_allowlist, web_network_allowlist
from delta_harness.tools.base import (
    ConfirmFn,
    ToolError,
    bounded_tool_output,
    config_section,
    require_confirmation,
)

__all__ = [
    "validate_web_url",
    "validate_web_allowlist",
    "webfetch",
    "websearch",
]

DEFAULT_SEARCH_ENDPOINT = "https://html.duckduckgo.com/html/"
DEFAULT_TIMEOUT_SEC = 15
DEFAULT_MAX_FETCH_BYTES = 200_000
MAX_REDIRECTS = 3
_USER_AGENT = "DeltaHarness/0.4 (read-only web tools)"
_TEST_RESOLVER_IP = "93.184.216.34"

# Special-use / non-global ranges that Python's ``is_global`` may classify as
# global in some versions (e.g. IETF protocol assignments 192.0.0.0/24).
_NON_PUBLIC_NETWORKS = tuple(
    ipaddress.ip_network(entry)
    for entry in (
        "0.0.0.0/8",
        "10.0.0.0/8",
        "100.64.0.0/10",
        "127.0.0.0/8",
        "169.254.0.0/16",
        "172.16.0.0/12",
        "192.0.0.0/24",
        "192.0.2.0/24",
        "192.88.99.0/24",
        "192.168.0.0/16",
        "198.18.0.0/15",
        "198.51.100.0/24",
        "203.0.113.0/24",
        "224.0.0.0/4",
        "240.0.0.0/4",
        "255.255.255.255/32",
        "::/128",
        "::1/128",
        "64:ff9b::/96",
        "100::/64",
        "2001:db8::/32",
        "2001:10::/28",
        "2001::/32",
        "2002::/16",
        "fc00::/7",
        "fe80::/10",
        "ff00::/8",
    )
)

Resolver = Callable[[str, int], Sequence[str]]


def _process_control_or_space(raw: str) -> bool:
    return any(ord(char) < 32 or ord(char) == 127 or char.isspace() for char in raw)


def _is_public_address(value: str) -> bool:
    try:
        address = ipaddress.ip_address(value.strip("[ ]"))
    except ValueError:
        return False
    if any(
        address.version == network.version and address in network
        for network in _NON_PUBLIC_NETWORKS
    ):
        return False
    if (
        address.is_private
        or address.is_loopback
        or address.is_link_local
        or address.is_multicast
        or address.is_reserved
        or address.is_unspecified
        or getattr(address, "is_site_local", False)
    ):
        return False
    return bool(address.is_global)


def _default_resolver(host: str, port: int) -> list[str]:
    try:
        infos = socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)
    except OSError as exc:
        raise ToolError(
            f"cannot resolve host {host!r}: {exc}", code="network_error"
        ) from exc
    addresses: list[str] = []
    for item in infos:
        sockaddr = item[4]
        if isinstance(sockaddr, tuple) and sockaddr:
            address = str(sockaddr[0])
            if address not in addresses:
                addresses.append(address)
    return addresses


def _normalized_resolver_addresses(result: Any) -> list[str]:
    if isinstance(result, (str, bytes)):
        return [str(result)]
    addresses: list[str] = []
    if not isinstance(result, Iterable):
        return addresses
    for item in result:
        if isinstance(item, str):
            addresses.append(item)
        elif isinstance(item, (tuple, list)) and len(item) >= 5 and isinstance(item[4], (tuple, list)):
            addresses.append(str(item[4][0]))
        elif isinstance(item, (tuple, list)) and item and isinstance(item[0], str):
            addresses.append(str(item[0]))
    return addresses


def _host_has_digits_or_hex_labels(host: str) -> bool:
    return all(
        re.fullmatch(r"(?:0[xX][0-9a-fA-F]+|[0-9]+)", label) is not None
        for label in host.split(".")
    )


def _is_noncanonical_ipv4_host(host: str) -> bool:
    """Detect integer/hex/octal/short IPv4 forms before DNS resolution."""
    if not host:
        return False
    if "%" in host:
        return True
    if ":" in host:
        return False
    labels = host.split(".")
    if not (1 <= len(labels) <= 4):
        return False
    if not _host_has_digits_or_hex_labels(host):
        return False
    try:
        ipaddress.IPv4Address(host)
    except ValueError:
        return True
    return False


def _validate_web_url_parts(
    url: str,
) -> tuple[str, Any, str, int | None, ipaddress.IPv4Address | ipaddress.IPv6Address | None]:
    """Validate URL syntax/host and return literal IP if the host is an IP."""
    raw = str(url or "").strip()
    if not raw:
        raise ToolError("URL must not be empty", code="invalid_arguments")
    if len(raw) > 2048:
        raise ToolError("URL is too long (max 2048 chars)", code="invalid_arguments")
    if _process_control_or_space(raw):
        raise ToolError(
            "URL must not contain whitespace or control characters",
            code="invalid_arguments",
        )
    try:
        parsed = urlparse(raw)
    except ValueError as exc:
        raise ToolError(f"invalid URL: {exc}", code="invalid_arguments") from exc
    scheme = parsed.scheme.lower()
    if scheme not in {"http", "https"}:
        raise ToolError(
            "only http:// and https:// URLs are allowed", code="url_not_allowed"
        )
    if parsed.username is not None or parsed.password is not None:
        raise ToolError(
            "URL must not contain embedded credentials", code="url_not_allowed"
        )
    host = (parsed.hostname or "").strip().lower().rstrip(".")
    if not host:
        raise ToolError("URL must include a hostname", code="invalid_arguments")
    try:
        port = parsed.port
    except ValueError as exc:
        raise ToolError(f"invalid URL port: {exc}", code="invalid_arguments") from exc
    if (
        host == "localhost"
        or host == "localhost.localdomain"
        or host.endswith(".localhost")
        or host.endswith(".localdomain")
        or host.endswith(".local")
        or host.endswith(".internal")
    ):
        raise ToolError(
            f"local or internal host is not allowed: {host}", code="url_not_allowed"
        )
    if _is_noncanonical_ipv4_host(host):
        raise ToolError(
            f"non-canonical IP address is not allowed: {host}",
            code="url_not_allowed",
        )
    try:
        literal_ip = ipaddress.ip_address(host)
    except ValueError:
        literal_ip = None
    if literal_ip is not None and not _is_public_address(str(literal_ip)):
        raise ToolError(
            f"non-public IP address is not allowed: {host}",
            code="url_not_allowed",
        )
    return raw, parsed, host, port, literal_ip


def validate_web_url(
    url: str,
    *,
    resolver: Resolver | None = None,
    transport: httpx.BaseTransport | None = None,
) -> str:
    """Validate an outbound http(s) URL and reject local/private SSRF targets."""
    raw, parsed, host, port, literal_ip = _validate_web_url_parts(url)
    if literal_ip is not None:
        return raw
    if transport is not None and resolver is None:
        # Only the offline test MockTransport may bypass DNS; any real custom
        # transport must provide an explicit resolver so public-IP validation
        # cannot be skipped by accident.
        if not isinstance(transport, httpx.MockTransport):
            raise ToolError(
                "custom transport requires an explicit resolver for DNS/public "
                "address validation",
                code="network_error",
            )
        return raw
    effective_resolver = resolver or _default_resolver
    effective_port = port or (443 if parsed.scheme.lower() == "https" else 80)
    addresses = _normalized_resolver_addresses(
        effective_resolver(host, effective_port)
    )
    if not addresses:
        raise ToolError(
            f"host {host!r} resolved to no addresses", code="network_error"
        )
    for address in addresses:
        if not _is_public_address(address):
            raise ToolError(
                f"host {host!r} resolves to a non-public address",
                code="url_not_allowed",
            )
    return raw


class _PinnedNetworkBackend(httpcore.NetworkBackend):
    """httpcore backend that connects only to pre-validated IP addresses.

    The hostname is kept for the HTTP ``Host`` header and TLS SNI/certificate
    verification; only the TCP destination is pinned.  Any other host (for
    example a redirect target that bypassed validation) fails closed.
    """

    def __init__(self, pinned: Mapping[str, tuple[str, ...]]) -> None:
        self._pinned = {
            str(host).lower(): tuple(addresses)
            for host, addresses in pinned.items()
            if addresses
        }
        self.connected: list[tuple[str, str, int]] = []
        self._base = httpcore.SyncBackend()

    def _addresses_for(self, host: str, port: int) -> tuple[str, ...]:
        normalized = str(host or "").lower().rstrip(".")
        addresses = self._pinned.get(normalized)
        if not addresses:
            raise httpcore.ConnectError(
                f"host {normalized!r} has no pinned address for port {port}"
            )
        for address in addresses:
            if not _is_public_address(address):
                raise httpcore.ConnectError(
                    f"pinned address for {normalized!r} is not public"
                )
        return addresses

    def connect_tcp(
        self,
        host: str,
        port: int,
        timeout: float | None = None,
        local_address: str | None = None,
        socket_options: Iterable[Any] | None = None,
    ) -> httpcore.NetworkStream:
        addresses = self._addresses_for(host, port)
        last_error: Exception | None = None
        for address in addresses:
            try:
                stream = self._base.connect_tcp(
                    address,
                    port,
                    timeout=timeout,
                    local_address=local_address,
                    socket_options=socket_options,
                )
            except (httpcore.ConnectError, httpcore.ConnectTimeout, OSError) as exc:
                last_error = exc
                continue
            self.connected.append((str(host), address, int(port)))
            return stream
        raise httpcore.ConnectError(
            f"cannot connect to pinned address for {host!r}: {last_error}"
        )

    def connect_unix_socket(self, *args: Any, **kwargs: Any) -> httpcore.NetworkStream:
        raise httpcore.ConnectError("unix sockets are not allowed for web tools")

    def sleep(self, seconds: float) -> None:
        self._base.sleep(seconds)


class _PinnedTransport(httpx.BaseTransport):
    """Synchronous httpx transport backed by a pinned-IP httpcore pool."""

    def __init__(
        self,
        pinned: Mapping[str, tuple[str, ...]],
        *,
        timeout_sec: int,
    ) -> None:
        self.backend = _PinnedNetworkBackend(pinned)
        self._pool = httpcore.ConnectionPool(
            ssl_context=httpx.create_ssl_context(),
            network_backend=self.backend,
        )
        self._timeout = float(timeout_sec)

    def handle_request(self, request: httpx.Request) -> httpx.Response:
        url = request.url
        core_request = httpcore.Request(
            method=request.method,
            url=httpcore.URL(
                scheme=url.raw_scheme,
                host=url.raw_host,
                port=url.port,
                target=url.raw_path,
            ),
            headers=request.headers.raw,
            content=request.stream,
            extensions={
                "timeout": {
                    "connect": self._timeout,
                    "read": self._timeout,
                    "write": self._timeout,
                    "pool": self._timeout,
                }
            },
        )
        try:
            response = self._pool.handle_request(core_request)
        except httpcore.TimeoutException as exc:
            raise httpx.ReadTimeout(str(exc), request=request) from exc
        except httpcore.NetworkError as exc:
            raise httpx.ConnectError(str(exc), request=request) from exc
        except httpcore.HTTPError as exc:
            raise httpx.TransportError(str(exc), request=request) from exc
        return httpx.Response(
            status_code=response.status,
            headers=response.headers,
            stream=httpx.ByteStream(response.read()),
            extensions=response.extensions,
            request=request,
        )

    def close(self) -> None:
        self._pool.close()


def validate_web_allowlist(
    url: str,
    config: Mapping[str, Any] | None,
    *,
    tool: str | None = None,
) -> list[str]:
    """Enforce the optional web network allowlist for *url* (empty = public).

    Manual confirmation is still required regardless; the allowlist only
    narrows which hosts may be contacted.
    """
    allowlist = web_network_allowlist(config, tool=tool)
    if not allowlist:
        return []
    parsed = urlparse(str(url or "").strip())
    host = (parsed.hostname or "").strip().lower().rstrip(".")
    if not host:
        raise ToolError("URL must include a hostname", code="invalid_arguments")
    if not host_matches_allowlist(host, allowlist):
        raise ToolError(
            f"host {host!r} is not in the web network allowlist",
            code="url_not_allowed",
        )
    return allowlist


def _resolve_validated_addresses(
    url: str,
    *,
    resolver: Resolver | None = None,
    transport: httpx.BaseTransport | None = None,
) -> tuple[str, tuple[str, ...]]:
    """Return ``(validated_url, public_ip_addresses)`` for *url*.

    DNS is resolved exactly once here; the returned addresses are then pinned
    into the HTTP connection so a rebinding resolver cannot redirect it.
    """
    validated, parsed, host, port, literal = _validate_web_url_parts(url)
    if literal is not None:
        return validated, (str(literal),)
    if transport is not None and resolver is None:
        # Offline MockTransport tests do not open sockets; other custom
        # transports fail closed without explicit DNS validation.
        if not isinstance(transport, httpx.MockTransport):
            raise ToolError(
                "custom transport requires an explicit resolver for DNS/public "
                "address validation",
                code="network_error",
            )
        return validated, ()
    effective_resolver = resolver or _default_resolver
    effective_port = port or (443 if parsed.scheme.lower() == "https" else 80)
    addresses = _normalized_resolver_addresses(effective_resolver(host, effective_port))
    if not addresses:
        raise ToolError(
            f"host {host!r} resolved to no addresses", code="network_error"
        )
    if not all(_is_public_address(address) for address in addresses):
        raise ToolError(
            f"host {host!r} resolves to a non-public address",
            code="url_not_allowed",
        )
    return validated, tuple(addresses)


@contextmanager
def _http_client(
    *,
    timeout_sec: int,
    transport: httpx.BaseTransport | None = None,
    client: httpx.Client | None = None,
    pinned: Mapping[str, tuple[str, ...]] | None = None,
) -> Iterator[httpx.Client]:
    if client is not None:
        yield client
        return
    if transport is None and pinned:
        owned_transport: httpx.BaseTransport | None = _PinnedTransport(
            pinned, timeout_sec=timeout_sec
        )
    else:
        owned_transport = transport
    try:
        with httpx.Client(
            timeout=float(timeout_sec),
            transport=owned_transport,
            follow_redirects=False,
            trust_env=False,
            headers={"User-Agent": _USER_AGENT},
        ) as created:
            yield created
    finally:
        if isinstance(owned_transport, _PinnedTransport):
            owned_transport.close()


class _HTMLTextExtractor(HTMLParser):
    _BLOCK_TAGS = frozenset(
        {
            "article",
            "br",
            "div",
            "footer",
            "h1",
            "h2",
            "h3",
            "h4",
            "h5",
            "h6",
            "header",
            "hr",
            "li",
            "main",
            "nav",
            "ol",
            "p",
            "pre",
            "section",
            "table",
            "tr",
            "ul",
        }
    )

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self._parts: list[str] = []
        self._skip_depth = 0

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        lowered = tag.lower()
        if lowered in {"script", "style", "noscript", "template"}:
            self._skip_depth += 1
        elif lowered in self._BLOCK_TAGS:
            self._parts.append("\n")

    def handle_startendtag(
        self, tag: str, attrs: list[tuple[str, str | None]]
    ) -> None:
        if tag.lower() in self._BLOCK_TAGS:
            self._parts.append("\n")

    def handle_endtag(self, tag: str) -> None:
        lowered = tag.lower()
        if lowered in {"script", "style", "noscript", "template"}:
            self._skip_depth = max(0, self._skip_depth - 1)
        elif lowered in self._BLOCK_TAGS:
            self._parts.append("\n")

    def handle_data(self, data: str) -> None:
        if self._skip_depth == 0:
            self._parts.append(data)

    def text(self) -> str:
        raw = "".join(self._parts)
        lines = [" ".join(line.split()) for line in raw.splitlines()]
        return "\n".join(line for line in lines if line)


def _html_to_text(value: str) -> str:
    parser = _HTMLTextExtractor()
    try:
        parser.feed(value)
        parser.close()
    except Exception:
        return value
    return parser.text()


def _extract_attrs(raw: str) -> dict[str, str]:
    attrs: dict[str, str] = {}
    for match in re.finditer(
        r"([a-zA-Z_:][-a-zA-Z0-9_:.]*)\s*=\s*"
        r"(?:\"([^\"]*)\"|'([^']*)'|([^\s\"'>]+))",
        raw,
        re.S,
    ):
        name = match.group(1).lower()
        value = next(
            (group for group in match.groups()[1:] if group is not None), ""
        )
        attrs[name] = html_lib.unescape(value)
    return attrs


def _strip_html(fragment: str) -> str:
    text = re.sub(r"<[^>]+>", " ", fragment, flags=re.S)
    return " ".join(html_lib.unescape(text).split())


def _decode_search_url(href: str) -> str:
    raw = html_lib.unescape(str(href or "").strip())
    if raw.startswith("//"):
        raw = "https:" + raw
    parsed = urlparse(raw)
    if parsed.netloc.lower().endswith("duckduckgo.com") and parsed.path.startswith("/l/"):
        target = parse_qs(parsed.query).get("uddg", [None])[0]
        if target:
            return unquote(target)
    return raw


def _parse_search_html(html_text: str) -> list[tuple[str, str, str]]:
    results: list[list[str]] = []
    for match in re.finditer(
        r"<a\b([^>]*)>(.*?)</a>", html_text, flags=re.I | re.S
    ):
        attrs = _extract_attrs(match.group(1))
        classes = attrs.get("class", "").split()
        if "result__a" not in classes and "result__link" not in classes:
            continue
        href = _decode_search_url(attrs.get("href", ""))
        title = _strip_html(match.group(2))
        if not href.startswith(("http://", "https://")):
            continue
        results.append([title or href, href, ""])
    snippets = [
        _strip_html(match.group(3))
        for match in re.finditer(
            r"<([a-zA-Z0-9]+)\b([^>]*class=(?:\"[^\"]*result__snippet[^\"]*\"|"
            r"'[^']*result__snippet[^']*')[^>]*)>(.*?)</\1>",
            html_text,
            flags=re.I | re.S,
        )
    ]
    for index, snippet in enumerate(snippets):
        if index < len(results):
            results[index][2] = snippet
    return [(item[0], item[1], item[2]) for item in results]


def _validate_timeout(timeout_sec: int) -> int:
    if isinstance(timeout_sec, bool) or not isinstance(timeout_sec, int):
        raise ToolError("timeout_sec must be an integer", code="invalid_arguments")
    if timeout_sec < 1 or timeout_sec > 60:
        raise ToolError(
            "timeout_sec must be between 1 and 60", code="invalid_arguments"
        )
    return timeout_sec


def _search_endpoint(config: Mapping[str, Any] | None, explicit: str | None) -> str:
    if explicit is not None and str(explicit).strip():
        return str(explicit).strip()
    tools = config_section(config, "tools")
    for key in ("websearch", "web_search"):
        section = tools.get(key) if isinstance(tools, Mapping) else None
        if isinstance(section, Mapping):
            endpoint = section.get("endpoint")
            if isinstance(endpoint, str) and endpoint.strip():
                return endpoint.strip()
        if isinstance(tools, Mapping):
            direct = tools.get(f"{key}_endpoint")
            if isinstance(direct, str) and direct.strip():
                return direct.strip()
    return DEFAULT_SEARCH_ENDPOINT


def websearch(
    query: str,
    *,
    max_results: int = 5,
    timeout_sec: int = DEFAULT_TIMEOUT_SEC,
    endpoint: str | None = None,
    transport: httpx.BaseTransport | None = None,
    client: httpx.Client | None = None,
    resolver: Resolver | None = None,
    guard: Any | None = None,
    vault: LocalTokenVault | None = None,
    conn: sqlite3.Connection | None = None,
    session_id: str = "session-1",
    config: Mapping[str, Any] | None = None,
    workspace: Any = None,
    confirm_fn: ConfirmFn | None = None,
    epoch_number: int = 1,
    lane: str = "executor",
    turn_id: int | None = None,
) -> str:
    """Search the web (DuckDuckGo HTML endpoint by default); manual confirmation."""
    del guard, workspace  # kept for uniform tool signatures; network tools need no PathGuard
    if not isinstance(query, str) or not query.strip():
        raise ToolError("query must be a non-empty string", code="invalid_arguments")
    clean_query = " ".join(query.split())
    if len(clean_query) > 1000:
        raise ToolError(
            "query is too long (max 1000 chars)", code="invalid_arguments"
        )
    if isinstance(max_results, bool) or not isinstance(max_results, int):
        raise ToolError("max_results must be an integer", code="invalid_arguments")
    if max_results < 1 or max_results > 10:
        raise ToolError(
            "max_results must be between 1 and 10", code="invalid_arguments"
        )
    timeout = _validate_timeout(timeout_sec)
    vault = vault if vault is not None else LocalTokenVault()
    scrubbed_query = vault.scrub(clean_query).text
    search_url = _search_endpoint(config, endpoint)
    require_confirmation(
        "Web search requires manual confirmation (no network sandbox/allowlist):\n"
        f"  query: {scrubbed_query}\n"
        f"  endpoint: {search_url}",
        confirm_fn,
    )
    validate_web_allowlist(search_url, config, tool="websearch")
    validated_url, addresses = _resolve_validated_addresses(
        search_url, resolver=resolver, transport=transport
    )
    parsed_endpoint = urlparse(validated_url)
    pinned = {
        (parsed_endpoint.hostname or "").lower(): addresses
    } if addresses else None
    try:
        with _http_client(
            timeout_sec=timeout,
            transport=transport,
            client=client,
            pinned=pinned,
        ) as http:
            (
                response_status,
                response_headers,
                body,
                _truncated,
                response_encoding,
            ) = _stream_get_bounded(
                http,
                validated_url,
                max_bytes=DEFAULT_MAX_FETCH_BYTES,
                params={"q": scrubbed_query},
            )
    except httpx.HTTPError as exc:
        raise ToolError(
            f"web search failed: {vault.scrub(str(exc)).text}"[:500],
            code="web_error",
        ) from exc
    if 300 <= response_status < 400:
        raise ToolError(
            f"web search redirected unexpectedly (HTTP {response_status})",
            code="http_error",
        )
    if response_status >= 400:
        raise ToolError(
            f"web search failed with HTTP {response_status}",
            code="http_error",
        )
    mime = response_headers.get("content-type", "").split(";", 1)[0].strip().lower()
    if not _allowed_content_type(mime):
        raise ToolError(
            f"unsupported content-type: {mime or 'unknown'}",
            code="unsupported_content_type",
        )
    if _looks_binary(body):
        raise ToolError(
            "binary content is not supported",
            code="unsupported_content_type",
        )
    try:
        html_text = body.decode(response_encoding or "utf-8", "replace")
    except LookupError:
        html_text = body.decode("utf-8", "replace")
    results = _parse_search_html(html_text)[:max_results]
    if not results:
        return "No results found."
    lines: list[str] = []
    for index, (title, url, snippet) in enumerate(results, start=1):
        lines.append(f"{index}. {title}")
        lines.append(f"   {url}")
        if snippet:
            lines.append(f"   {snippet[:500]}")
    raw_output = vault.scrub("\n".join(lines)).text
    return bounded_tool_output(
        raw_output,
        config=config,
        vault=vault,
        conn=conn,
        session_id=session_id,
        tool_name="websearch",
        command_or_target=scrubbed_query,
        epoch_number=epoch_number,
        lane=lane,
        turn_id=turn_id,
    )


def _validate_fetch_bytes(max_bytes: int) -> int:
    if isinstance(max_bytes, bool) or not isinstance(max_bytes, int):
        raise ToolError("max_bytes must be an integer", code="invalid_arguments")
    if max_bytes < 1024 or max_bytes > 1_000_000:
        raise ToolError(
            "max_bytes must be between 1024 and 1000000", code="invalid_arguments"
        )
    return max_bytes


def _allowed_content_type(mime: str) -> bool:
    if not mime:
        return False
    allowed_exact = {
        "application/json",
        "application/ld+json",
        "application/xml",
        "application/xhtml+xml",
        "application/javascript",
        "application/rss+xml",
        "application/atom+xml",
    }
    if mime in allowed_exact:
        return True
    if mime.startswith("text/"):
        return True
    if mime.endswith("+json") or mime.endswith("+xml"):
        return True
    return False


def _looks_binary(data: bytes) -> bool:
    return b"\x00" in data[:4096]


def _is_sensitive_query_key(key: str) -> bool:
    normalized = "".join(
        ch for ch in str(key or "").casefold() if ch.isalnum()
    )
    if not normalized:
        return False
    if normalized in {
        "key",
        "auth",
        "code",
        "sig",
        "signature",
        "pwd",
        "passwd",
        "password",
        "token",
        "secret",
    }:
        return True
    return normalized.endswith(
        (
            "key",
            "token",
            "secret",
            "password",
            "passwd",
            "pwd",
            "authorization",
            "credential",
            "credentials",
            "signature",
        )
    )


def _scrub_redirect_url(url: str, vault: LocalTokenVault) -> str:
    scrubbed = vault.scrub(url).text
    # Percent-encode vault placeholder brackets so they cannot corrupt URL
    # parsing when they land inside userinfo/query while preserving the
    # non-secret placeholder semantics.
    scrubbed = re.sub(
        r"\[(SEC_\d+)\]",
        lambda match: "%5B" + match.group(1) + "%5D",
        scrubbed,
    )
    try:
        parts = urlsplit(scrubbed)
        if parts.query:
            pairs = parse_qsl(parts.query, keep_blank_values=True)
            changed = False
            rebuilt: list[tuple[str, str]] = []
            for key, value in pairs:
                new_value = value
                if value and (
                    _is_sensitive_query_key(key)
                    or vault.scrub(f"{key}={value}").text != f"{key}={value}"
                ):
                    new_value = "[REDACTED]"
                if new_value != value:
                    changed = True
                rebuilt.append((key, new_value))
            if changed:
                scrubbed = urlunsplit(
                    (
                        parts.scheme,
                        parts.netloc,
                        parts.path,
                        urlencode(rebuilt),
                        parts.fragment,
                    )
                )
    except ValueError:
        pass
    return vault.scrub(scrubbed).text


def _stream_get_bounded(
    http: httpx.Client,
    url: str,
    *,
    max_bytes: int,
    params: Mapping[str, str] | None = None,
) -> tuple[int, httpx.Headers, bytes, bool, str | None]:
    """GET *url* while reading at most ``max_bytes`` of the response body."""
    with http.stream("GET", url, params=params) as response:
        status = int(response.status_code)
        headers = httpx.Headers(response.headers)
        encoding = response.encoding
        if status in {301, 302, 303, 307, 308} or status >= 400:
            return status, headers, b"", False, encoding
        chunks: list[bytes] = []
        total = 0
        truncated = False
        for chunk in response.iter_bytes():
            if not chunk:
                continue
            remaining = max_bytes - total
            if len(chunk) > remaining:
                if remaining > 0:
                    chunks.append(chunk[:remaining])
                    total += remaining
                truncated = True
                break
            chunks.append(chunk)
            total += len(chunk)
            if total >= max_bytes:
                # We may have reached exactly max_bytes; check for more data
                # on the next iteration to mark truncation accurately.
                continue
        return status, headers, b"".join(chunks), truncated, encoding


def webfetch(
    url: str,
    *,
    timeout_sec: int = DEFAULT_TIMEOUT_SEC,
    max_bytes: int = DEFAULT_MAX_FETCH_BYTES,
    transport: httpx.BaseTransport | None = None,
    client: httpx.Client | None = None,
    resolver: Resolver | None = None,
    guard: Any | None = None,
    vault: LocalTokenVault | None = None,
    conn: sqlite3.Connection | None = None,
    session_id: str = "session-1",
    config: Mapping[str, Any] | None = None,
    workspace: Any = None,
    confirm_fn: ConfirmFn | None = None,
    epoch_number: int = 1,
    lane: str = "executor",
    turn_id: int | None = None,
) -> str:
    """Fetch public http(s) text content with SSRF checks, bounds and scrubbing."""
    del guard, workspace
    if not isinstance(url, str) or not url.strip():
        raise ToolError("url must be a non-empty string", code="invalid_arguments")
    timeout = _validate_timeout(timeout_sec)
    max_bytes = _validate_fetch_bytes(max_bytes)
    vault = vault if vault is not None else LocalTokenVault()
    scrubbed_url = vault.scrub(url.strip()).text
    require_confirmation(
        "Web fetch requires manual confirmation (no network sandbox/allowlist):\n"
        f"  url: {scrubbed_url}\n"
        f"  max_bytes: {max_bytes}",
        confirm_fn,
    )
    current = scrubbed_url
    visited: set[str] = set()
    response_status: int | None = None
    response_headers = httpx.Headers()
    selected = b""
    truncated = False
    response_encoding: str | None = None
    try:
        for redirect_index in range(MAX_REDIRECTS + 1):
            validate_web_allowlist(current, config, tool="webfetch")
            current, addresses = _resolve_validated_addresses(
                current, resolver=resolver, transport=transport
            )
            parsed_current = urlparse(current)
            pinned = {
                (parsed_current.hostname or "").lower(): addresses
            } if addresses else None
            with _http_client(
                timeout_sec=timeout,
                transport=transport,
                client=client,
                pinned=pinned,
            ) as http:
                (
                    response_status,
                    response_headers,
                    selected,
                    truncated,
                    response_encoding,
                ) = _stream_get_bounded(
                    http,
                    current,
                    max_bytes=max_bytes,
                )
            if response_status not in {301, 302, 303, 307, 308}:
                break
            location = response_headers.get("location")
            if not location:
                raise ToolError(
                    "redirect response has no Location header",
                    code="http_error",
                )
            if redirect_index >= MAX_REDIRECTS:
                raise ToolError("too many redirects", code="http_error")
            scrubbed_location = _scrub_redirect_url(location, vault)
            try:
                next_url = _scrub_redirect_url(
                    urljoin(current, scrubbed_location), vault
                )
            except ValueError as exc:
                raise ToolError(
                    f"invalid redirect target URL: {exc}",
                    code="url_not_allowed",
                ) from exc
            validate_web_allowlist(next_url, config, tool="webfetch")
            visited.add(current)
            if next_url in visited:
                raise ToolError("redirect loop detected", code="http_error")
            current = next_url
    except httpx.HTTPError as exc:
        raise ToolError(
            f"web fetch failed: {vault.scrub(str(exc)).text}"[:500],
            code="web_error",
        ) from exc
    if response_status is None:
        raise ToolError("web fetch failed without a response", code="web_error")
    if response_status >= 400:
        raise ToolError(
            f"web fetch failed with HTTP {response_status} for "
            f"{vault.scrub(current).text}",
            code="http_error",
        )
    content_type_header = response_headers.get("content-type", "")
    mime = content_type_header.split(";", 1)[0].strip().lower()
    if not _allowed_content_type(mime):
        raise ToolError(
            f"unsupported content-type: {mime or 'unknown'}",
            code="unsupported_content_type",
        )
    if _looks_binary(selected):
        raise ToolError(
            "binary content is not supported",
            code="unsupported_content_type",
        )
    try:
        text = selected.decode(response_encoding or "utf-8", "replace")
    except LookupError:
        text = selected.decode("utf-8", "replace")
    if mime in {"text/html", "application/xhtml+xml"}:
        text = _html_to_text(text)
    header = "\n".join(
        [
            f"URL: {vault.scrub(current).text}",
            f"Status: {response_status}",
            f"Content-Type: {mime or 'unknown'}",
            "",
        ]
    )
    raw_output = header + text
    if truncated:
        raw_output += f"\n... [truncated at {max_bytes} bytes]"
    return bounded_tool_output(
        raw_output,
        config=config,
        vault=vault,
        conn=conn,
        session_id=session_id,
        tool_name="webfetch",
        command_or_target=vault.scrub(current).text,
        epoch_number=epoch_number,
        lane=lane,
        turn_id=turn_id,
    )
