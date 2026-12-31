"""Local Token Vault: secret scrubbing and write-back de-tokenization guard.

Raw secret values only live in memory on a :class:`LocalTokenVault` instance.
Free text that leaves the process (HTTP, SQLite, artifacts) must be wrapped in
:class:`ScrubbedText`, which can only be produced by :meth:`LocalTokenVault.scrub`.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import subprocess
import tomllib
import unicodedata
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any

from delta_harness.procenv import clean_env

__all__ = [
    "LocalTokenVault",
    "PLACEHOLDER_RE",
    "ScrubbedText",
    "WriteBackViolation",
    "shannon_entropy",
    "strip_ansi",
]

# CSI / OSC / two-character ESC sequences.
_ANSI_RE = re.compile(
    r"\x1b(?:\[[0-?]*[ -/]*[@-~]|\][^\x07\x1b]*(?:\x07|\x1b\\)|[@-Z\\-_])"
)

PLACEHOLDER_RE = re.compile(r"\[SEC_\d+\]")
_SEC_ID_RE = re.compile(r"\[SEC_(\d+)\]")

_PROOF = object()


@dataclass(frozen=True)
class ScrubbedText:
    """A string that has passed through :class:`LocalTokenVault`."""

    text: str
    _proof: object = field(default=None, repr=False, compare=False)

    def __post_init__(self) -> None:
        if self._proof is not _PROOF:
            raise TypeError(
                "ScrubbedText cannot be constructed directly; use "
                "LocalTokenVault.scrub()"
            )

    @classmethod
    def _trusted(cls, text: str) -> "ScrubbedText":
        return cls(text=text, _proof=_PROOF)

    def __str__(self) -> str:
        return self.text

    def __len__(self) -> int:
        return len(self.text)


class WriteBackViolation(PermissionError):
    """Raised when a ``[SEC_XX]`` placeholder tries to escape its origin."""


def strip_ansi(text: str) -> str:
    """Remove ANSI escape sequences before secret detection."""
    if "\x1b" not in text:
        return text
    return _ANSI_RE.sub("", text)


def shannon_entropy(value: str) -> float:
    """Shannon entropy in bits per character."""
    if not value:
        return 0.0
    total = len(value)
    counts = Counter(value)
    return -sum((count / total) * math.log2(count / total) for count in counts.values())


# --- Detection patterns -----------------------------------------------------

_PREFIX_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"(?<![A-Za-z0-9])gh[pousr]_[A-Za-z0-9]{20,}(?![A-Za-z0-9])"),
    re.compile(
        r"(?<![A-Za-z0-9])github_pat_[A-Za-z0-9_]{16,}(?![A-Za-z0-9_])"
    ),
    re.compile(r"(?<![A-Za-z0-9])glpat-[A-Za-z0-9_-]{12,}(?![A-Za-z0-9_-])"),
    re.compile(r"(?<![A-Za-z0-9])npm_[A-Za-z0-9]{16,}(?![A-Za-z0-9])"),
    re.compile(r"(?<![A-Za-z0-9])xox[abprs]-[A-Za-z0-9-]{10,}(?![A-Za-z0-9-])"),
    re.compile(r"(?<![A-Za-z0-9])AIza[0-9A-Za-z_-]{16,}(?![0-9A-Za-z_-])"),
    re.compile(
        r"(?<![A-Za-z0-9])(?:sk|rk)_(?:live|test)_[A-Za-z0-9]{8,}"
        r"(?![A-Za-z0-9])"
    ),
    re.compile(r"(?<![A-Za-z0-9])whsec_[A-Za-z0-9]{16,}(?![A-Za-z0-9])"),
    re.compile(r"(?<![A-Za-z0-9])pypi-[A-Za-z0-9_-]{16,}(?![A-Za-z0-9_-])"),
    re.compile(r"(?<![A-Za-z0-9])ya29\.[A-Za-z0-9_-]{16,}(?![A-Za-z0-9_-])"),
    re.compile(r"(?<![A-Za-z0-9])sk-[A-Za-z0-9_-]{4,}(?![A-Za-z0-9_-])"),
    re.compile(r"(?<![A-Za-z0-9])AKIA[0-9A-Z]{16}(?![0-9A-Z])"),
    re.compile(
        r"(?<![A-Za-z0-9])eyJ[A-Za-z0-9_-]{10,}(?:\.[A-Za-z0-9_-]+){0,2}"
        r"(?![A-Za-z0-9_-])"
    ),
)
# Literal markers every match of the matching prefix pattern must contain;
# used as a cheap fail-closed prefilter before running the full regex.
_PREFIX_MARKERS: tuple[tuple[str, ...], ...] = (
    ("ghp_", "gho_", "ghu_", "ghs_", "ghr_"),
    ("github_pat_",),
    ("glpat-",),
    ("npm_",),
    ("xoxb-", "xoxa-", "xoxp-", "xoxr-", "xoxs-"),
    ("AIza",),
    ("sk_live_", "sk_test_", "rk_live_", "rk_test_"),
    ("whsec_",),
    ("pypi-",),
    ("ya29.",),
    ("sk-",),
    ("AKIA",),
    ("eyJ",),
)

_CREDENTIAL_URL_RE = re.compile(
    r"""(?ix)
    \b[a-z][a-z0-9+.-]*://
    [^/@\s?#:]*
    :
    (?P<password>[^@/\s?#"'<>]+)
    @
    """
)

_KEYWORD_ASSIGN_RE = re.compile(
    r"""(?ix)
    (?<![A-Za-z0-9])
    (?P<keyword>
       api[_-]?keys?|apikeys?|access[_-]?keys?|secret[_-]?keys?|
       private[_-]?keys?|access[_-]?tokens?|refresh[_-]?tokens?|
       client[_-]?secrets?|auth(?:orization)?s?|tokens?|secrets?|
       passwords?|passwds?|pwds?|keys?
    )
    (?![A-Za-z0-9_])
    \s*[:=]\s*
    (?:
        "(?P<dquoted>[^"\r\n]{6,})"
      | '(?P<squoted>[^'\r\n]{6,})'
      | (?:(?P<scheme>[A-Za-z][A-Za-z0-9_-]*)\s+)?
        (?P<value>[^\s"',;<>()\[\]{}]{6,})
    )
    """
)

_KEYWORD_SPACE_RE = re.compile(
    r"""(?ix)
    (?<![A-Za-z0-9])
    (?P<keyword>
       api[_-]?keys?|apikeys?|access[_-]?tokens?|auth(?:orization)?s?|
       tokens?|secrets?|passwords?|passwds?|pwds?|keys?
    )
    (?![A-Za-z0-9_])
    [ \t]+
    (?:
        "(?P<dquoted>[^"\r\n]{6,})"
      | '(?P<squoted>[^'\r\n]{6,})'
      | (?P<value>[^\s"',;<>()\[\]{}]{16,})
    )
    """
)

# Quoted JSON-style keys (including keys/values escaped inside another JSON
# string, e.g. ``{\"token\":\"...\"}``).  Key names are normalized by
# lowercasing and removing ``_``, ``-``, ``.`` before suffix matching; only the
# value span is replaced so the surrounding JSON stays syntactically valid.
_JSON_SECRET_SUFFIXES = (
    "token",
    "secret",
    "password",
    "passwd",
    "pwd",
    "passphrase",
    "apikey",
    "accesskey",
    "secretkey",
    "privatekey",
    "authorization",
    "cookie",
    "credential",
    "credentials",
)
_JSON_CONFUSABLES = str.maketrans(
    {
        "\u0430": "a",
        "\u0432": "b",
        "\u0435": "e",
        "\u043a": "k",
        "\u043c": "m",
        "\u043d": "h",
        "\u043e": "o",
        "\u043f": "p",
        "\u0440": "p",
        "\u0441": "c",
        "\u0442": "t",
        "\u0443": "y",
        "\u0445": "x",
        "\u0455": "s",
        "\u0456": "i",
        "\u0458": "j",
        "\u03b1": "a",
        "\u03b5": "e",
        "\u03b9": "i",
        "\u03ba": "k",
        "\u03bd": "v",
        "\u03bf": "o",
        "\u03c1": "p",
        "\u03c4": "t",
        "\u03c5": "u",
        "\u03c7": "x",
    }
)
_JSON_TOKEN_COUNT_PREFIXES = frozenset(
    {
        "max",
        "min",
        "prompt",
        "completion",
        "total",
        "input",
        "output",
        "cached",
        "cache",
        "cachehit",
        "cachewrite",
        "cachereadinput",
        "cachecreation",
        "cachecreationinput",
        "promptcachehit",
        "rawinput",
        "reasoning",
        "budget",
        "context",
        "used",
        "remaining",
        "limit",
        "num",
        "count",
        "reserved",
        "available",
    }
)
_JSON_SIMPLE_ESCAPES = {
    '"': '"',
    "'": "'",
    "\\": "\\",
    "/": "/",
    "b": "\b",
    "f": "\f",
    "n": "\n",
    "r": "\r",
    "t": "\t",
}

_KEYWORD_ASSIGN_STEMS = (
    "api",
    "access",
    "secret",
    "private",
    "refresh",
    "client",
    "auth",
    "token",
    "password",
    "passwd",
    "pwd",
    "key",
)
_KEYWORD_SPACE_STEMS = (
    "api",
    "access",
    "auth",
    "token",
    "secret",
    "password",
    "passwd",
    "pwd",
    "key",
)
_HEX_CANDIDATE_RE = re.compile(
    r"(?<![0-9A-Za-z])[0-9A-Fa-f]{16,}(?![0-9A-Za-z])"
)


@lru_cache(maxsize=256)
def _registered_secret_pattern(secret: str) -> re.Pattern[str]:
    """Match a registered secret raw, case-folded, escaped, or %-encoded."""
    if len(secret) < 4:
        return re.compile(re.escape(secret), re.IGNORECASE if secret.isascii() else 0)
    parts: list[str] = []
    for char in secret:
        if ord(char) < 128:
            code = ord(char)
            alternatives = [
                re.escape(char),
                rf"%{code:02x}",
                rf"%25{code:02x}",
                rf"%u{code:04x}",
                rf"\\u{code:04x}",
                rf"\\x{code:02x}",
            ]
            if char == "/":
                alternatives.append(r"\\/")
            parts.append("(?:" + "|".join(alternatives) + ")")
        else:
            encoded = "".join(f"%{byte:02x}" for byte in char.encode("utf-8"))
            parts.append(f"(?:{re.escape(char)}|{re.escape(encoded)})")
    return re.compile("".join(parts), re.IGNORECASE)


def sanitize_surrogates(text: str) -> str:
    """Replace lone UTF-16 surrogates with U+FFFD so SQLite/UTF-8 is safe."""
    try:
        text.encode("utf-8")
        return text
    except UnicodeEncodeError:
        return "".join(
            "\ufffd" if 0xD800 <= ord(ch) <= 0xDFFF else ch for ch in text
        )

_BASE64_CANDIDATE_RE = re.compile(
    r"(?<![A-Za-z0-9_\-+/])[A-Za-z0-9+/_-]{16,}={0,2}(?![A-Za-z0-9_\-+/])"
)

_SENSITIVE_ORIGIN_NAMES = frozenset(
    {
        "env",
        "local.env",
        "environment.json",
        "auth.json",
        "credentials.json",
        "credentials.jsonc",
        "secrets.json",
        "secrets.jsonc",
        "tokens.txt",
        "tokens.json",
        "id_rsa",
        "id_ed25519",
        "id_ecdsa",
        "id_dsa",
        "opencode.json",
        "opencode.jsonc",
        "harness.config.json",
        "harness.config.jsonc",
        "config.json",
        "config.jsonc",
        "settings.json",
        "appsettings.json",
        "notes.txt",
        "generic.txt",
    }
)
_STRICT_ORIGIN_TOKEN_RE = re.compile(
    r"(?<![A-Za-z0-9_./+=-])[A-Za-z0-9_./+=-]{10,}(?![A-Za-z0-9_./+=-])"
)
_HEX_DIGITS = frozenset("0123456789abcdefABCDEF")

_KEYWORD_STOPVALUES = {
    "true",
    "false",
    "null",
    "none",
    "undefined",
    "os.environ",
    "os.getenv",
    "changeme",
    "placeholder",
    "redacted",
}
_KEYWORD_STOP_PREFIXES = ("[SEC_", "$", "{", "%", "<")
_PATHLIKE_VALUE_RE = re.compile(
    r"(?i)^(?:[A-Za-z0-9_.-]+[\\/])*[A-Za-z0-9_.-]+"
    r"\.(?:jsonc?|txt|md|rst|py|js|jsx|ts|tsx|log|toml|ya?ml|env|ini|cfg|conf|"
    r"key|pem|pfx|db|sqlite3?|csv|xml|html?|css|sh|ps1|bat|cmd|lock)$"
)
_NEUTRAL_ASSIGN_RE = re.compile(
    r"""(?ix)
    (?<![A-Za-z0-9_])
    (?P<keyword>value|note|other)
    (?![A-Za-z0-9_])
    \s*[:=]\s*
    (?:
        "(?P<dquoted>[^"\r\n]{6,})"
      | '(?P<squoted>[^'\r\n]{6,})'
      | (?P<value>[^\s"',;<>()\[\]{}]{6,})
    )
    """
)


def _looks_like_path_value(value: str) -> bool:
    return _PATHLIKE_VALUE_RE.fullmatch(str(value or "").strip()) is not None


def _looks_like_low_entropy_token(value: str) -> bool:
    text = str(value or "").strip()
    if len(text) < 12 or len(text) > 128:
        return False
    if any(ch.isspace() for ch in text):
        return False
    if _looks_like_path_value(text):
        return False
    if text.lower() in _KEYWORD_STOPVALUES:
        return False
    if text.startswith(_KEYWORD_STOP_PREFIXES):
        return False
    if not all(ch.isalnum() or ch in "_-./+=" for ch in text):
        return False
    if len(set(text)) <= 2:
        return True
    letters = sum(1 for ch in text if ch.isalpha())
    digits = sum(1 for ch in text if ch.isdigit())
    return letters >= 2 and digits >= 2 and shannon_entropy(text) < 3.8


def _normalize_json_key(key: str) -> str:
    folded = (
        unicodedata.normalize("NFKD", str(key))
        .casefold()
        .translate(_JSON_CONFUSABLES)
    )
    return "".join(ch for ch in folded if ch.isalnum())


def _is_token_count_name(normalized: str) -> bool:
    if not normalized.endswith("tokens"):
        return False
    return normalized[: -len("tokens")] in _JSON_TOKEN_COUNT_PREFIXES


def _is_sensitive_json_key(key: str) -> bool:
    normalized = _normalize_json_key(key)
    if not normalized:
        return False
    if normalized == "auth":
        return True
    if normalized.endswith(_JSON_SECRET_SUFFIXES):
        return True
    if normalized.endswith("s"):
        singular = normalized[:-1]
        if singular == "auth":
            return True
        if singular.endswith(_JSON_SECRET_SUFFIXES):
            if normalized.endswith("tokens") and _is_token_count_name(normalized):
                return False
            return True
    return False


def _identifier_around(text: str, position: int) -> str:
    start = position
    while start > 0 and (
        text[start - 1].isalnum() or text[start - 1] == "_"
    ):
        start -= 1
    end = position
    while end < len(text) and (text[end].isalnum() or text[end] == "_"):
        end += 1
    return text[start:end]


def _is_safe_keyword_match(text: str, match: re.Match[str]) -> bool:
    keyword = match.groupdict().get("keyword") or ""
    if not keyword:
        return False
    identifier = _identifier_around(text, match.start())
    return _is_token_count_name(_normalize_json_key(identifier))


def _plain_json_string_span(
    text: str, pos: int, quote: str
) -> tuple[int, int, int] | None:
    """Return ``(content_start, content_end, after_close)`` for a quoted string."""
    n = len(text)
    if pos >= n or text[pos] != quote:
        return None
    i = pos + 1
    while i < n:
        ch = text[i]
        if ch == "\\":
            i += 2
            continue
        if ch == quote:
            return pos + 1, i, i + 1
        if ch in "\r\n":
            return None
        i += 1
    return None


def _json_unescape_with_map(raw: str) -> tuple[str, list[int]]:
    """Decode JSON-style escapes and map each decoded offset back to ``raw``."""
    decoded: list[str] = []
    offsets: list[int] = []
    i = 0
    n = len(raw)
    while i < n:
        ch = raw[i]
        if ch != "\\" or i + 1 >= n:
            decoded.append(ch)
            offsets.append(i)
            i += 1
            continue
        esc = raw[i + 1]
        if esc == "u" and i + 5 < n:
            try:
                decoded_char = chr(int(raw[i + 2 : i + 6], 16))
            except ValueError:
                pass
            else:
                decoded.append(decoded_char)
                offsets.append(i)
                i += 6
                continue
        mapped = _JSON_SIMPLE_ESCAPES.get(esc)
        if mapped is None:
            mapped = esc
        decoded.append(mapped)
        offsets.append(i)
        i += 2
    offsets.append(n)
    return "".join(decoded), offsets


def _scan_embedded_json_string(
    text: str,
    start: int,
    end: int,
    candidates: list[tuple[int, int, int]],
    span_map: list[int] | None,
) -> None:
    raw = text[start:end]
    if ":" not in raw:
        return
    decoded, local_map = _json_unescape_with_map(raw)
    if span_map is None:
        child_map = [start + offset for offset in local_map]
    else:
        child_map = [span_map[start + offset] for offset in local_map]
    _scan_json_layer(decoded, candidates, child_map)


def _scan_json_layer(
    text: str,
    candidates: list[tuple[int, int, int]],
    span_map: list[int] | None = None,
) -> None:
    """Scan one JSON layer in a single pass with a container stack."""
    n = len(text)
    if n == 0:
        return
    # Frame: [container_kind, inside_sensitive_value, pending_sensitive_value]
    stack: list[list[object]] = [["root", False, False]]
    i = 0
    while i < n:
        ch = text[i]
        if ch in ('"', "'"):
            if i > 0 and text[i - 1] == "\\":
                i += 1
                continue
            parsed = _plain_json_string_span(text, i, ch)
            if parsed is None:
                i += 1
                continue
            start, end, after = parsed
            j = after
            while j < n and text[j] in " \t\r\n":
                j += 1
            frame = stack[-1]
            content = text[start:end]
            if j < n and text[j] == ":":
                key_text = content
                if "\\" in content:
                    key_text, _ = _json_unescape_with_map(content)
                frame[2] = bool(key_text and _is_sensitive_json_key(key_text))
                i = after
                continue
            sensitive = bool(frame[1] or frame[2])
            frame[2] = False
            if sensitive:
                _append_json_value_candidate(candidates, text, start, end, span_map)
            else:
                _scan_embedded_json_string(
                    text, start, end, candidates, span_map
                )
            i = after
            continue
        if ch in "{[":
            frame = stack[-1]
            sensitive = bool(frame[1] or frame[2])
            frame[2] = False
            stack.append([ch, sensitive, False])
            i += 1
            continue
        if ch in "}]":
            if len(stack) > 1:
                stack.pop()
            else:
                stack[-1][2] = False
            i += 1
            continue
        if ch == ",":
            stack[-1][2] = False
            i += 1
            continue
        if ch == ":" or ch.isspace():
            i += 1
            continue
        stack[-1][2] = False
        i += 1


def _has_raw_escaped_quotes(text: str) -> bool:
    """Return True when escaped-quote JSON appears outside plain strings."""
    lowered = text.lower()
    if (
        '\\"' not in text
        and "\\'" not in text
        and "\\u0022" not in lowered
        and "\\u0027" not in lowered
    ):
        return False
    n = len(text)
    i = 0
    while i < n:
        ch = text[i]
        if ch in ('"', "'") and (i == 0 or text[i - 1] != "\\"):
            parsed = _plain_json_string_span(text, i, ch)
            if parsed is not None:
                i = parsed[2]
                continue
        if ch == "\\" and i + 1 < n:
            nxt = text[i + 1]
            if nxt in ('"', "'"):
                return True
            if (
                nxt in ("u", "U")
                and i + 5 < n
                and text[i + 2 : i + 6].lower() in ("0022", "0027")
            ):
                return True
        i += 1
    return False


def _collect_json_candidates(
    text: str, candidates: list[tuple[int, int, int]]
) -> None:
    lowered = text.lower()
    if (
        '"' not in text
        and "'" not in text
        and "\\u0022" not in lowered
        and "\\u0027" not in lowered
    ):
        return
    if _has_raw_escaped_quotes(text):
        decoded, raw_map = _json_unescape_with_map(text)
        _scan_json_layer(decoded, candidates, raw_map)
    else:
        _scan_json_layer(text, candidates)


def _append_json_value_candidate(
    candidates: list[tuple[int, int, int]],
    text: str,
    start: int,
    end: int,
    span_map: list[int] | None,
) -> None:
    if end <= start:
        return
    value = text[start:end]
    if value.lower() in _KEYWORD_STOPVALUES:
        return
    if value.startswith(_KEYWORD_STOP_PREFIXES):
        return
    if span_map is not None:
        start = span_map[start]
        end = span_map[end]
        if end <= start:
            return
    candidates.append((start, end, 4))

_LOCKFILE_NAMES = (
    "uv.lock",
    "poetry.lock",
    "package-lock.json",
    "npm-shrinkwrap.json",
    "pnpm-lock.yaml",
    "yarn.lock",
    "Cargo.lock",
)


@lru_cache(maxsize=8)
def _collect_git_shas(root_str: str) -> frozenset[str]:
    root = Path(root_str)
    if not (root / ".git").exists():
        return frozenset()
    try:
        safe_env = clean_env(
            {
                "GIT_CONFIG_NOSYSTEM": "1",
                "GIT_CONFIG_GLOBAL": os.devnull,
                "GIT_ATTR_NOSYSTEM": "1",
                "GIT_OPTIONAL_LOCKS": "0",
            }
        )
        completed = subprocess.run(
            [
                "git",
                "--no-pager",
                "-c",
                "core.fsmonitor=false",
                "-c",
                "core.hooksPath=",
                "-c",
                "core.alternateRefsCommand=",
                "-c",
                "core.sshCommand=",
                "-C",
                root_str,
                "rev-list",
                "--all",
            ],
            capture_output=True,
            text=True,
            timeout=5,
            env=safe_env,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return frozenset()
    if completed.returncode != 0:
        return frozenset()
    return frozenset(
        line.strip().lower()
        for line in completed.stdout.splitlines()
        if re.fullmatch(r"[0-9a-fA-F]{40}", line.strip())
    )


@lru_cache(maxsize=8)
def _collect_lockfile_hashes(root_str: str) -> frozenset[str]:
    root = Path(root_str)
    hashes: set[str] = set()
    for name in _LOCKFILE_NAMES:
        candidate = root / name
        if not candidate.is_file():
            continue
        try:
            content = candidate.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            continue
        for match in re.finditer(
            r"sha(?:256|384|512)[-:]([A-Za-z0-9+/=]{20,})", content
        ):
            hashes.add(match.group(1))
        for match in re.finditer(r"\b[0-9a-fA-F]{64,}\b", content):
            hashes.add(match.group(0))
    return frozenset(hashes)


def _load_custom_patterns_file(
    path: str | os.PathLike[str] | None,
) -> tuple[tuple[str, re.Pattern[str]], ...]:
    """Load user TOML vault patterns; missing or invalid files are ignored."""
    if path is None:
        return ()
    pattern_path = Path(path)
    try:
        if not pattern_path.is_file():
            return ()
        data = tomllib.loads(pattern_path.read_text(encoding="utf-8"))
    except (OSError, ValueError, tomllib.TOMLDecodeError):
        return ()
    if not isinstance(data, Mapping):
        return ()
    raw_entries: Any = None
    for key in ("patterns", "custom_patterns"):
        if key in data:
            raw_entries = data[key]
            break
    if raw_entries is None:
        # Also accept a top-level [[rules]] list using name/regex entries.
        raw_entries = data.get("rules")
    if raw_entries is None:
        return ()

    entries: list[tuple[str, Any]] = []
    if isinstance(raw_entries, Mapping):
        entries = [(str(name), value) for name, value in raw_entries.items()]
    elif isinstance(raw_entries, list):
        entries = [
            (str(item.get("name") or f"pattern-{index}"), item)
            for index, item in enumerate(raw_entries, start=1)
            if isinstance(item, Mapping)
        ]
    else:
        return ()

    compiled: list[tuple[str, re.Pattern[str]]] = []
    for name, value in entries:
        regex_text: Any = None
        flags_text = ""
        if isinstance(value, str):
            regex_text = value
        elif isinstance(value, Mapping):
            regex_text = value.get("regex", value.get("pattern"))
            flags_text = str(value.get("flags") or "")
        if not isinstance(regex_text, str) or not regex_text:
            continue
        flags = 0
        lowered = flags_text.lower()
        if "i" in lowered or "ignorecase" in lowered:
            flags |= re.IGNORECASE
        if "m" in lowered or "multiline" in lowered:
            flags |= re.MULTILINE
        if "s" in lowered or "dotall" in lowered:
            flags |= re.DOTALL
        try:
            compiled.append((name, re.compile(regex_text, flags)))
        except re.error:
            continue
    return tuple(compiled)


def _canonical_path(path: str | os.PathLike[str]) -> str:
    raw = os.fspath(path)
    try:
        resolved = os.path.realpath(os.path.abspath(raw))
    except OSError:
        resolved = os.path.abspath(raw)
    return os.path.normcase(resolved)


def _is_sensitive_origin(origin: str | None) -> bool:
    if not origin:
        return False
    normalized = normalize_origin = str(origin).replace("\\", "/")
    parts = [part.lower() for part in normalized.split("/") if part]
    if not parts:
        return False
    basename = parts[-1]
    if basename in _SENSITIVE_ORIGIN_NAMES:
        return True
    if basename.startswith(".env"):
        return True
    if len(parts) >= 2 and parts[-2] == ".git" and basename == "config":
        return True
    if ".delta_harness" in parts:
        return True
    return False


def _decode_escapes_with_maps(
    text: str,
) -> tuple[str, list[int], list[int]] | None:
    """Decode ``\\uXXXX``/``\\xHH``/``%XX``/``%uXXXX`` while tracking offsets."""
    lowered = text.lower()
    if "\\u" not in lowered and "\\x" not in lowered and "%" not in text:
        return None
    decoded: list[str] = []
    starts: list[int] = []
    ends: list[int] = []
    changed = False
    index = 0
    length = len(text)
    while index < length:
        ch = text[index]
        consumed = 0
        decoded_char: str | None = None
        if ch == "\\" and index + 1 < length:
            marker = text[index + 1]
            if marker in ("u", "U") and index + 5 < length:
                digits = text[index + 2 : index + 6]
                if all(c in _HEX_DIGITS for c in digits):
                    try:
                        decoded_char = chr(int(digits, 16))
                        consumed = 6
                    except ValueError:
                        decoded_char = None
            elif marker in ("x", "X") and index + 3 < length:
                digits = text[index + 2 : index + 4]
                if all(c in _HEX_DIGITS for c in digits):
                    try:
                        decoded_char = chr(int(digits, 16))
                        consumed = 4
                    except ValueError:
                        decoded_char = None
            elif marker == "\\":
                if (
                    index + 7 < length
                    and text[index + 2] in ("u", "U")
                    and all(c in _HEX_DIGITS for c in text[index + 3 : index + 7])
                ):
                    try:
                        decoded_char = chr(int(text[index + 3 : index + 7], 16))
                        consumed = 7
                    except ValueError:
                        decoded_char = None
                elif (
                    index + 5 < length
                    and text[index + 2] in ("x", "X")
                    and all(c in _HEX_DIGITS for c in text[index + 3 : index + 5])
                ):
                    try:
                        decoded_char = chr(int(text[index + 3 : index + 5], 16))
                        consumed = 5
                    except ValueError:
                        decoded_char = None
                if decoded_char is None and consumed == 0:
                    decoded_char = "\\"
                    consumed = 2
            if decoded_char is None and consumed == 0:
                decoded_char = ch
                consumed = 1
        elif ch == "%":
            if index + 5 < length and text[index + 1] in ("u", "U"):
                digits = text[index + 2 : index + 6]
                if all(c in _HEX_DIGITS for c in digits):
                    try:
                        decoded_char = chr(int(digits, 16))
                        consumed = 6
                    except ValueError:
                        decoded_char = None
            if decoded_char is None and index + 2 < length:
                digits = text[index + 1 : index + 3]
                if all(c in _HEX_DIGITS for c in digits):
                    try:
                        decoded_char = chr(int(digits, 16))
                        consumed = 3
                    except ValueError:
                        decoded_char = None
            if decoded_char is None:
                decoded_char = ch
                consumed = 1
        else:
            decoded_char = ch
            consumed = 1
        if consumed > 1 and decoded_char != text[index : index + consumed]:
            changed = True
        decoded.append(decoded_char or "")
        starts.append(index)
        ends.append(index + consumed)
        index += consumed
    if not changed:
        return None
    return "".join(decoded), starts, ends


class LocalTokenVault:
    """Session-local mapping of secrets to ``[SEC_XX]`` handles."""

    def __init__(
        self,
        *,
        repo_root: str | os.PathLike[str] | None = None,
        extra_allowlist: Iterable[str] = (),
        redact_entropy_min_hex: float = 3.0,
        redact_entropy_min_base64: float = 4.5,
        hex_min_length: int = 16,
        base64_min_length: int = 16,
        include_repo_git_shas: bool = True,
        include_lockfile_hashes: bool = True,
        custom_patterns_file: str | os.PathLike[str] | None = None,
        custom_patterns: Iterable[str] = (),
    ) -> None:
        self._secrets: dict[str, str] = {}
        self._placeholders: dict[str, str] = {}
        self._origins: dict[str, set[str]] = {}
        self._allowlist_exact: set[str] = set()
        self._allowlist_lower: set[str] = set()
        root = Path(repo_root).resolve() if repo_root is not None else Path.cwd().resolve()
        resolved_patterns_file: str | os.PathLike[str] | None = custom_patterns_file
        if custom_patterns_file is not None:
            candidate_path = Path(custom_patterns_file)
            if not candidate_path.is_absolute():
                resolved_patterns_file = root / candidate_path
        self._repo_root = root
        self._custom_patterns_file = resolved_patterns_file
        self._custom_pattern_args: tuple[str, ...] = tuple(
            str(item)
            for item in custom_patterns
            if isinstance(item, str) and item
        )
        self._custom_patterns: list[tuple[str, re.Pattern[str]]] = []
        self._rebuild_custom_patterns()
        self._next_id = 1
        self.refresh_next_id()
        self._hex_entropy_min = redact_entropy_min_hex
        self._base64_entropy_min = redact_entropy_min_base64
        self._hex_min_length = hex_min_length
        self._base64_min_length = base64_min_length

        if include_repo_git_shas:
            for sha in _collect_git_shas(str(root)):
                self.allow_hash(sha)
        if include_lockfile_hashes:
            for digest in _collect_lockfile_hashes(str(root)):
                self.allow_hash(digest)
        for value in extra_allowlist:
            self.allow(value)

    def _rebuild_custom_patterns(self) -> None:
        compiled: list[tuple[str, re.Pattern[str]]] = list(
            _load_custom_patterns_file(self._custom_patterns_file)
        )
        for index, raw_pattern in enumerate(self._custom_pattern_args, start=1):
            try:
                compiled.append((f"custom-{index}", re.compile(raw_pattern)))
            except re.error:
                continue
        self._custom_patterns = compiled

    def reload_custom_patterns(
        self,
        custom_patterns_file: str | os.PathLike[str] | None = None,
        *,
        custom_patterns: Iterable[str] | None = None,
        replace_file: bool = False,
    ) -> int:
        """Reload custom redaction patterns without dropping known secrets."""
        if custom_patterns_file is not None:
            candidate = Path(custom_patterns_file)
            if not candidate.is_absolute():
                candidate = self._repo_root / candidate
            self._custom_patterns_file = str(candidate)
        elif replace_file:
            self._custom_patterns_file = None
        if custom_patterns is not None:
            self._custom_pattern_args = tuple(
                str(item)
                for item in custom_patterns
                if isinstance(item, str) and item
            )
        self._rebuild_custom_patterns()
        return len(self._custom_patterns)

    # --- Allowlist ---------------------------------------------------------

    def allow(self, value: str) -> None:
        """Explicitly allowlist a value so it is never redacted."""
        if not value:
            return
        self._allowlist_exact.add(value)
        self._allowlist_lower.add(value.lower())

    def allow_hash(self, value: str) -> None:
        """Allowlist a hash, tolerating ``sha256:`` / ``sha512-`` prefixes."""
        cleaned = re.sub(r"^sha(?:256|384|512)[-:]", "", value.strip())
        self.allow(cleaned)

    def internal_hash(self, data: bytes | str) -> str:
        """Compute a harness-internal SHA-256 hash and allowlist it."""
        payload = data.encode("utf-8") if isinstance(data, str) else bytes(data)
        digest = hashlib.sha256(payload).hexdigest()
        self.allow_hash(digest)
        return digest

    def is_allowlisted(self, value: str) -> bool:
        return value in self._allowlist_exact or value.lower() in self._allowlist_lower

    def _prefix_spans(self, text: str) -> list[tuple[int, int, int]]:
        spans: list[tuple[int, int, int]] = []
        for pattern, markers in zip(_PREFIX_PATTERNS, _PREFIX_MARKERS):
            if not any(marker in text for marker in markers):
                continue
            for match in pattern.finditer(text):
                if match.start() == match.end():
                    continue
                spans.append((match.start(), match.end(), 3))
        return spans

    def _entropy_spans(self, text: str) -> list[tuple[int, int, int]]:
        spans: list[tuple[int, int, int]] = []
        for match in _HEX_CANDIDATE_RE.finditer(text):
            value = match.group(0)
            if len(value) < self._hex_min_length:
                continue
            # Router request IDs (``req-<uuid4 hex>``) are correlation handles,
            # not secrets; keep them stable unless a registered secret matches
            # (registered spans above still win). Same-hex content elsewhere
            # remains redacted.
            if (
                len(value) == 32
                and match.start() >= 4
                and text[match.start() - 4 : match.start()].lower() == "req-"
            ):
                continue
            if shannon_entropy(value) < self._hex_entropy_min:
                continue
            spans.append((match.start(), match.end(), 1))
        for match in _BASE64_CANDIDATE_RE.finditer(text):
            value = match.group(0)
            raw_value = value.rstrip("=")
            length = len(raw_value)
            if length < self._base64_min_length:
                continue
            entropy = shannon_entropy(raw_value)
            if length <= 22:
                # 16-22 char tokens are common real API-key lengths.  Accept
                # high-ish entropy candidates with mixed character classes,
                # while keeping ordinary English words (lower entropy) safe.
                if entropy < min(self._base64_entropy_min, 3.95):
                    continue
                has_lower = any(ch.islower() for ch in raw_value)
                has_upper = any(ch.isupper() for ch in raw_value)
                has_digit = any(ch.isdigit() for ch in raw_value)
                classes = int(has_lower) + int(has_upper) + int(has_digit)
                if classes < 3 and not (
                    entropy >= 4.2 and (has_digit or (has_lower and has_upper))
                ):
                    continue
            elif entropy < self._base64_entropy_min:
                continue
            spans.append((match.start(), match.end(), 1))
        return spans

    # --- Scrubbing ---------------------------------------------------------

    def register_secret(
        self,
        value: str,
        *,
        origin_path: str | os.PathLike[str] | None = None,
    ) -> str | None:
        """Register a known secret so it is always replaced by a handle."""
        if value is None:
            return None
        secret = str(value)
        if not secret.strip():
            return None
        origin = _canonical_path(origin_path) if origin_path is not None else None
        return self._intern(secret, origin)

    def scrub(
        self,
        text: str,
        *,
        origin_path: str | os.PathLike[str] | None = None,
    ) -> ScrubbedText:
        """Strip ANSI codes, redact secrets, and return :class:`ScrubbedText`."""
        if not isinstance(text, str):
            raise TypeError("vault.scrub expects a str")
        cleaned = strip_ansi(sanitize_surrogates(text))
        origin = _canonical_path(origin_path) if origin_path is not None else None

        candidates: list[tuple[int, int, int]] = []  # (start, end, priority)
        registered_spans: dict[tuple[int, int], str] = {}

        # Explicitly registered provider keys / vault secrets are redacted
        # even when their format is unknown, case-folded, or encoded.
        if self._secrets and cleaned:
            for secret in sorted(self._secrets.values(), key=len, reverse=True):
                if not secret:
                    continue
                pattern = _registered_secret_pattern(secret)
                for match in pattern.finditer(cleaned):
                    if match.start() == match.end():
                        continue
                    span = (match.start(), match.end())
                    candidates.append((span[0], span[1], 6))
                    registered_spans[span] = secret

        for _name, custom_pattern in self._custom_patterns:
            for match in custom_pattern.finditer(cleaned):
                if match.start() == match.end():
                    continue
                candidates.append((match.start(), match.end(), 4))

        if "://" in cleaned and "@" in cleaned:
            for match in _CREDENTIAL_URL_RE.finditer(cleaned):
                candidates.append((match.start("password"), match.end("password"), 4))

        candidates.extend(self._prefix_spans(cleaned))

        # Also detect secrets written with Unicode/hex/percent escapes such as
        # ``\u0067hp_...`` or ``\u0073\u006b-...`` and map the redacted span
        # back to the raw escaped form so no prefix fragments remain.
        decoded = _decode_escapes_with_maps(cleaned)
        if decoded is not None:
            decoded_text, starts, ends = decoded
            for start, end, priority in (
                self._prefix_spans(decoded_text) + self._entropy_spans(decoded_text)
            ):
                if start >= len(starts) or end <= start:
                    continue
                raw_start = starts[start]
                raw_end = ends[min(end - 1, len(ends) - 1)]
                if raw_end > raw_start:
                    candidates.append((raw_start, raw_end, priority))

        # Prefilters below use an exact substring check only for ASCII text.
        # Non-ASCII text keeps the original regex scan because ``re.IGNORECASE``
        # has Unicode case-folding edge cases (e.g. long s, Kelvin sign).
        ascii_lower = cleaned.lower() if cleaned.isascii() else None

        if ascii_lower is None or any(
            stem in ascii_lower for stem in _KEYWORD_ASSIGN_STEMS
        ):
            for match in _KEYWORD_ASSIGN_RE.finditer(cleaned):
                if _is_safe_keyword_match(cleaned, match):
                    continue
                if match.group("dquoted") is not None:
                    start, end = match.span("dquoted")
                    value = match.group("dquoted")
                elif match.group("squoted") is not None:
                    start, end = match.span("squoted")
                    value = match.group("squoted")
                else:
                    start, end = match.span("value")
                    value = match.group("value")
                    if match.group("scheme") is not None:
                        start = match.start("scheme")
                following = cleaned[end : end + 1]
                if following in {"(", "["}:
                    continue
                if value.lower() in _KEYWORD_STOPVALUES:
                    continue
                if value.startswith(_KEYWORD_STOP_PREFIXES):
                    continue
                if _looks_like_path_value(value):
                    continue
                candidates.append((start, end, 2))

        if ascii_lower is None or any(
            stem in ascii_lower for stem in _KEYWORD_SPACE_STEMS
        ):
            for match in _KEYWORD_SPACE_RE.finditer(cleaned):
                if _is_safe_keyword_match(cleaned, match):
                    continue
                if match.group("dquoted") is not None:
                    start, end = match.span("dquoted")
                    value = match.group("dquoted")
                elif match.group("squoted") is not None:
                    start, end = match.span("squoted")
                    value = match.group("squoted")
                else:
                    start, end = match.span("value")
                    value = match.group("value")
                if value.lower() in _KEYWORD_STOPVALUES:
                    continue
                if value.startswith(_KEYWORD_STOP_PREFIXES):
                    continue
                if _looks_like_path_value(value):
                    continue
                candidates.append((start, end, 2))

        if ascii_lower is None or any(
            stem in ascii_lower for stem in ("value", "note", "other")
        ):
            for match in _NEUTRAL_ASSIGN_RE.finditer(cleaned):
                if match.group("dquoted") is not None:
                    start, end = match.span("dquoted")
                    value = match.group("dquoted")
                elif match.group("squoted") is not None:
                    start, end = match.span("squoted")
                    value = match.group("squoted")
                else:
                    start, end = match.span("value")
                    value = match.group("value")
                if not _looks_like_low_entropy_token(value):
                    continue
                candidates.append((start, end, 2))

        _collect_json_candidates(cleaned, candidates)

        candidates.extend(self._entropy_spans(cleaned))

        if _is_sensitive_origin(origin):
            for match in _STRICT_ORIGIN_TOKEN_RE.finditer(cleaned):
                start, end = match.span()
                token = cleaned[start:end]
                while end > start and cleaned[end - 1] == ".":
                    end -= 1
                token = cleaned[start:end]
                if len(token) < 12 or self.is_allowlisted(token):
                    continue
                has_letter = any(ch.isalpha() for ch in token)
                has_digit = any(ch.isdigit() for ch in token)
                has_lower = any(ch.islower() for ch in token)
                has_upper = any(ch.isupper() for ch in token)
                entropy = shannon_entropy(token)
                homogeneous = len(set(token)) == 1 and 16 <= len(token) <= 32
                if (
                    (has_letter and has_digit)
                    or (entropy >= 3.8 and (has_digit or (has_lower and has_upper)))
                    or homogeneous
                ):
                    candidates.append((start, end, 2))

        # Earliest span wins; for equal start prefer priority then length.
        candidates.sort(key=lambda item: (item[0], -item[2], -(item[1] - item[0])))
        placeholder_spans = [
            (match.start(), match.end())
            for match in PLACEHOLDER_RE.finditer(cleaned)
        ]
        accepted: list[tuple[int, int]] = []
        cursor = -1
        for start, end, _priority in candidates:
            # Existing [SEC_NN] handles are already scrubbed; never re-intern
            # them as a new secret when scrubbed text passes through again.
            if any(start < p_end and end > p_start for p_start, p_end in placeholder_spans):
                continue
            if start < cursor:
                continue
            accepted.append((start, end))
            cursor = end

        if not accepted:
            return ScrubbedText._trusted(cleaned)

        parts: list[str] = []
        cursor = 0
        for start, end in accepted:
            parts.append(cleaned[cursor:start])
            registered_value = registered_spans.get((start, end))
            if registered_value is not None:
                parts.append(self._intern(registered_value, origin))
            else:
                secret = cleaned[start:end]
                if self.is_allowlisted(secret):
                    parts.append(secret)
                else:
                    parts.append(self._intern(secret, origin))
            cursor = end
        parts.append(cleaned[cursor:])
        return ScrubbedText._trusted("".join(parts))

    def scrub_str(
        self,
        text: str,
        *,
        origin_path: str | os.PathLike[str] | None = None,
    ) -> str:
        return self.scrub(text, origin_path=origin_path).text

    def scrub_value(self, value: Any) -> Any:
        """Recursively scrub strings/bytes inside tool arguments or payloads."""
        return self._scrub_any(value)

    def _scrub_any(self, value: Any) -> Any:
        if isinstance(value, str):
            return self.scrub(value).text
        if isinstance(value, (bytes, bytearray)):
            decoded = bytes(value).decode("utf-8", errors="replace")
            return self.scrub(decoded).text
        if isinstance(value, list):
            return [self._scrub_any(item) for item in value]
        if isinstance(value, tuple):
            return tuple(self._scrub_any(item) for item in value)
        if isinstance(value, Mapping):
            return {key: self._scrub_any(item) for key, item in value.items()}
        return value

    def _scrub_tool_call(self, call: Any) -> Any:
        if not isinstance(call, Mapping):
            return self._scrub_any(call)
        result: dict[str, Any] = {}
        for key, value in call.items():
            if key == "id":
                # Tool-call IDs are protocol pairing handles, not secrets.
                result[key] = value
            else:
                result[key] = self._scrub_any(value)
        return result

    def scrub_message(self, message: Mapping[str, Any]) -> dict[str, Any]:
        """Scrub one chat message while preserving tool-call pairing IDs.

        ``tool_calls[].id`` and ``tool_call_id`` are kept verbatim so assistant
        calls and tool results stay paired across requests and transcript
        reloads. Content, arguments and all other text fields are scrubbed.
        """
        result: dict[str, Any] = {}
        for key, value in message.items():
            if key == "tool_call_id":
                result[key] = value
            elif key == "tool_calls" and isinstance(value, list):
                result[key] = [self._scrub_tool_call(item) for item in value]
            else:
                result[key] = self._scrub_any(value)
        return result

    def scrub_tool_calls_json(
        self, tool_calls: Sequence[Mapping[str, Any]]
    ) -> ScrubbedText:
        """Serialize tool calls with scrubbed arguments and verbatim IDs."""
        scrubbed_calls = [self._scrub_tool_call(call) for call in tool_calls]
        payload = json.dumps(scrubbed_calls, ensure_ascii=False, sort_keys=True)
        return ScrubbedText._trusted(payload)

    def _intern(self, secret: str, origin: str | None) -> str:
        placeholder = self._placeholders.get(secret)
        if placeholder is None:
            placeholder = f"[SEC_{self._next_id:02d}]"
            self._next_id += 1
            self._placeholders[secret] = placeholder
            self._secrets[placeholder] = secret
            self._origins[placeholder] = set()
        if origin is not None:
            self._origins[placeholder].add(origin)
        return placeholder

    # --- Introspection (never returns originals) ---------------------------

    def known_placeholders(self) -> list[str]:
        return sorted(self._secrets)

    @property
    def custom_pattern_count(self) -> int:
        return len(self._custom_patterns)

    def refresh_next_id(self) -> None:
        """Ensure ``_next_id`` is at least one above every placeholder issued
        by this vault instance.

        The counter is monotonic: seeding it above placeholder ids loaded from
        SQLite must never be undone by a later refresh.
        """
        if self._next_id < 1:
            self._next_id = 1
        max_id = self._next_id - 1
        for placeholder in self._placeholders.values():
            match = _SEC_ID_RE.search(placeholder)
            if match:
                candidate = int(match.group(1))
                if candidate > max_id:
                    max_id = candidate
        self._next_id = max(self._next_id, max_id + 1, 1)

    @property
    def next_id(self) -> int:
        return self._next_id

    # --- Seeding from persisted state --------------------------------------

    def seed_next_id(self, existing: Iterable[str] | str) -> int:
        """Advance ``_next_id`` above every ``[SEC_NN]`` placeholder in *existing*.

        Used when resuming a session whose scrubbed text (SQLite ledger,
        receipts, transcripts) already contains ``[SEC_XX]`` handles: new
        secrets must never be mapped to an already-used placeholder.
        Returns the resulting ``_next_id``.
        """
        texts = [existing] if isinstance(existing, str) else existing
        max_id = self._next_id - 1
        for text in texts:
            if not text:
                continue
            for match in _SEC_ID_RE.finditer(str(text)):
                candidate = int(match.group(1))
                if candidate > max_id:
                    max_id = candidate
        if max_id >= self._next_id:
            self._next_id = max_id + 1
        return self._next_id

    def seed_from_ledger(
        self,
        conn: object,
        *,
        session_id: str | None = None,
    ) -> int:
        """Seed ``_next_id`` from ``[SEC_NN]`` placeholders already in SQLite."""
        from delta_harness.ledger.db import max_secret_placeholder_id

        max_id = max_secret_placeholder_id(conn, session_id=session_id)  # type: ignore[arg-type]
        if max_id >= self._next_id:
            self._next_id = max_id + 1
        return self._next_id

    def redact_registered(self, text: str) -> str:
        """Replace only registered secret values, leaving heuristics untouched.

        Used for structured exports that must preserve hashes/content hashes.
        """
        raw = str(text)
        for secret in sorted(self._secrets.values(), key=len, reverse=True):
            if secret:
                raw = raw.replace(secret, self._placeholders.get(secret, "[REDACTED]"))
        return raw

    def scrub_env(self, env: Mapping[str, str]) -> dict[str, str]:
        """Return a copy of *env* without any registered secret values."""
        if not self._secrets:
            return dict(env)
        secrets = [
            value.casefold()
            for value in self._secrets.values()
            if value
        ]
        cleaned: dict[str, str] = {}
        for key, value in env.items():
            folded = str(value).casefold()
            if any(secret in folded for secret in secrets):
                continue
            cleaned[key] = value
        return cleaned

    def origins_for(self, placeholder: str) -> frozenset[str]:
        return frozenset(self._origins.get(placeholder, set()))

    def __len__(self) -> int:
        return len(self._secrets)

    # --- Write-Back De-Tokenization Guard ----------------------------------

    @staticmethod
    def _as_text(text: str | ScrubbedText) -> str:
        if isinstance(text, ScrubbedText):
            return text.text
        if isinstance(text, str):
            return text
        raise TypeError("expected str or ScrubbedText")

    def contains_placeholders(self, text: str | ScrubbedText) -> bool:
        return PLACEHOLDER_RE.search(self._as_text(text)) is not None

    def restore_for_write(
        self,
        text: str | ScrubbedText,
        target_path: str | os.PathLike[str],
    ) -> str:
        """Restore placeholders only when writing to the original file path."""
        raw = self._as_text(text)
        placeholders = PLACEHOLDER_RE.findall(raw)
        if not placeholders:
            return raw
        target = _canonical_path(target_path)
        for placeholder in placeholders:
            if placeholder not in self._secrets:
                raise WriteBackViolation(
                    f"unknown placeholder {placeholder}; refusing to write it"
                )
            if target not in self._origins.get(placeholder, set()):
                raise WriteBackViolation(
                    f"{placeholder} may only be restored to its origin file"
                )
        return PLACEHOLDER_RE.sub(lambda match: self._secrets[match.group(0)], raw)

    def restore_for_shell(self, text: str | ScrubbedText) -> str:
        """Shell arguments never receive restored secrets."""
        raw = self._as_text(text)
        if PLACEHOLDER_RE.search(raw):
            raise WriteBackViolation(
                "de-tokenization into shell arguments is forbidden"
            )
        return raw

    def restore_for_http(self, text: str | ScrubbedText) -> str:
        """Outgoing HTTP payloads never receive restored secrets."""
        raw = self._as_text(text)
        if PLACEHOLDER_RE.search(raw):
            raise WriteBackViolation(
                "de-tokenization into outgoing HTTP payloads is forbidden"
            )
        return raw
