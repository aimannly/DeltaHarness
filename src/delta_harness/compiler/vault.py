"""Local Token Vault: secret scrubbing and write-back de-tokenization guard.

Raw secret values only live in memory on a :class:`LocalTokenVault` instance.
Free text that leaves the process (HTTP, SQLite, artifacts) must be wrapped in
:class:`ScrubbedText`, which can only be produced by :meth:`LocalTokenVault.scrub`.
"""

from __future__ import annotations

import base64
import bisect
import hashlib
import json
import keyword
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
_PREFIX_ANY_MARKER_RE = re.compile(
    "|".join(
        re.escape(marker) for markers in _PREFIX_MARKERS for marker in markers
    )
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
      | (?:(?P<scheme>[A-Za-z][A-Za-z0-9_-]*)[ \t]+)?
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
_HEX_RUN_RE = re.compile(
    r"(?<![0-9A-Za-z])(?:0[xX])?"
    r"[0-9A-Fa-f]{2}"
    r"(?:(?:[ \t\r\n:_,;-]*)(?:0[xX])?[0-9A-Fa-f]{2}){7,}"
    r"(?![0-9A-Za-z])"
)
_NUMERIC_ENTITY_RE = re.compile(r"&#(?:[xX][0-9A-Fa-f]+|[0-9]+);?")
_SAFE_UUID_RE = re.compile(
    r"(?<![0-9A-Fa-f])[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-"
    r"[0-9a-fA-F]{4}-[0-9a-fA-F]{12}(?![0-9A-Fa-f])"
)
_SAFE_SHA40_RE = re.compile(
    r"(?<![0-9A-Za-z])[0-9a-fA-F]{40}(?![0-9A-Za-z])"
)
_SAFE_TIMESTAMP_RE = re.compile(
    r"(?<![0-9A-Za-z])\d{4}-\d{2}-\d{2}(?:[T ]\d{2}:\d{2}"
    r"(?::\d{2}(?:\.\d+)?)?(?:Z|UTC|[+-]\d{2}:?\d{2})?)?(?![0-9A-Za-z])"
)
_SAFE_HASH_LABEL_RE = re.compile(
    r"(?ix)\b(?:sha-?(?:1|224|256|384|512)|md5|hash|digest|checksum)"
    r"\s*[:=]\s*[\"']?(?P<value>[0-9a-f]{32,128})(?![0-9A-Za-z])"
)
_SAFE_ID_LABEL_RE = re.compile(
    r"(?im)^[ \t]*(?:plainid\d*|id(?:_[A-Za-z0-9]+)*|uuid)"
    r"\s*[:=]\s*[\"']?(?P<value>[A-Za-z0-9_.:-]{8,})"
)
_SAFE_PLAIN_ID_RE = re.compile(
    r"(?<![A-Za-z0-9])(?:usr|order)[_-][A-Za-z0-9]{8,}(?![A-Za-z0-9])"
)
# DeltaHarness session IDs (``S-<12 hex>`` or test ids such as ``S-pilot``)
# are correlation handles, not secrets.  Keep them stable everywhere even
# when their hex portion would otherwise trip the entropy heuristics.
_SAFE_SESSION_ID_RE = re.compile(
    r"(?<![A-Za-z0-9_])S-[A-Za-z0-9][A-Za-z0-9_-]{2,}(?![A-Za-z0-9_])"
)
_HEX_DIR_SAFE_RE = re.compile(r"(?<=[\\/])[0-9A-Fa-f]{16,}(?=[\\/])")
_UNTRUSTED_MARKER_KEY = "_untrusted_tool_result"
_UNTRUSTED_MARKER_RE = re.compile(
    r"(?<![A-Za-z0-9_])_untrusted_tool_result(?![A-Za-z0-9_])"
)
_REFERENCE_SPAN_RES: tuple[re.Pattern[str], ...] = (
    re.compile(r"\$\{[^}\r\n]+\}"),
    re.compile(r"\{\{[^}\r\n]+\}\}"),
    re.compile(r"\{[A-Za-z_][A-Za-z0-9_.-]*:[^}\r\n]+\}"),
    re.compile(r"(?<![A-Za-z0-9_])\$[A-Za-z_][A-Za-z0-9_]*"),
)
_ZERO_WIDTH_CHARS = frozenset(
    "\u200b\u200c\u200d\u200e\u200f\u2060\ufeff\u00ad"
)
_SPLIT_CHUNK_RE = re.compile(
    r"(?<![^\s\u200b\u200c\u200d\u200e\u200f\u2060\ufeff\u00ad])"
    r"[^\s\u200b\u200c\u200d\u200e\u200f\u2060\ufeff\u00ad]{1,6}"
    r"(?=[\s\u200b\u200c\u200d\u200e\u200f\u2060\ufeff\u00ad]|$)"
)
_SPLIT_SEPARATOR_ONLY_RE = re.compile(
    r"[\s\u200b\u200c\u200d\u200e\u200f\u2060\ufeff\u00ad]+"
)
_ZERO_WIDTH_TRANS = str.maketrans(
    {char: " " for char in _ZERO_WIDTH_CHARS}
)
_SPLIT_MIN_COMPACTED = 13
_NEUTRAL_REDACT_KEYS = frozenset(
    {
        "value",
        "note",
        "other",
        "body",
        "content",
        "message",
        "msg",
        "text",
        "data",
        "code",
        "query",
        "label",
        "title",
        "name",
        "path",
        "url",
        "command",
        "description",
        "comment",
        "mysecret",
        "dbpassword",
        "clientsecret",
        "privatekey",
        "accesskey",
        "export",
    }
)


def _char_pattern(char: str) -> str:
    if ord(char) < 128:
        code = ord(char)
        alternatives = [
            re.escape(char),
            rf"%{code:02x}",
            rf"%25{code:02x}",
            rf"%u{code:04x}",
            rf"\\u{code:04x}",
            rf"\\\\u{code:04x}",
            rf"\\x{code:02x}",
            rf"\\\\x{code:02x}",
            rf"&#0*{code};",
            rf"&#[xX]0*{code:x};",
        ]
        if char == "/":
            alternatives.append(r"\\/")
        return "(?:" + "|".join(alternatives) + ")"
    encoded = "".join(f"%{byte:02x}" for byte in char.encode("utf-8"))
    return (
        "(?:"
        + re.escape(char)
        + "|"
        + re.escape(encoded)
        + f"|&#{ord(char)};|&#[xX]{ord(char):x};"
        + ")"
    )


def _registered_hex_pattern(secret: str) -> str:
    raw = secret.encode("utf-8")
    if not raw:
        return r"(?!)"
    pieces = [f"(?:0[xX])?{byte:02x}" for byte in raw]
    separator = r"(?:[ \t\r\n:_,;-]*)"
    return "(?:" + separator.join(pieces) + ")"


@lru_cache(maxsize=256)
def _registered_secret_pattern(secret: str) -> re.Pattern[str]:
    """Match a registered secret raw, encoded, split, escaped, or %-encoded."""
    if len(secret) < 4:
        return re.compile(re.escape(secret), re.IGNORECASE if secret.isascii() else 0)
    allow_whitespace = len(secret) >= 6
    gaps: list[str] = []
    for char in secret:
        gaps.append(_char_pattern(char))
    gap = (
        r"(?:[\s\u200b-\u200f\u2060\ufeff\u00ad]*)"
        if allow_whitespace
        else r"(?:[\u200b-\u200f\u2060\ufeff\u00ad]*)"
    )
    char_sequence = gap.join(gaps)
    hex_sequence = _registered_hex_pattern(secret)
    return re.compile(
        "(?:" + char_sequence + "|" + hex_sequence + ")",
        re.IGNORECASE,
    )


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
_PLAIN_LOW_TOKEN_RE = re.compile(
    r"(?<![A-Za-z0-9_])[A-Za-z0-9]{12,128}(?![A-Za-z0-9_])"
)
_PYTHON_KEYWORD_RE = re.compile(
    r"(?<![A-Za-z0-9_])(?:"
    + "|".join(
        re.escape(word) for word in sorted(keyword.kwlist, key=len, reverse=True)
    )
    + r")(?![A-Za-z0-9_])"
)
# Candidate collectors never flag keywords shorter than 6 characters; only
# those need a full-document safe span (and the substring prefilter keeps
# token-heavy logs cheap to scrub).
_SAFE_KEYWORD_SPAN_WORDS = tuple(
    word for word in keyword.kwlist if len(word) >= 6
)
_SAFE_KEYWORD_SPAN_RE = re.compile(
    r"(?<![A-Za-z0-9_])(?:"
    + "|".join(
        re.escape(word)
        for word in sorted(_SAFE_KEYWORD_SPAN_WORDS, key=len, reverse=True)
    )
    + r")(?![A-Za-z0-9_])"
)
_ATTRIBUTE_REFERENCE_RE = re.compile(
    r"(?<![A-Za-z0-9_])(?:[A-Za-z_][A-Za-z0-9_]*\.)+"
    r"[A-Za-z_][A-Za-z0-9_]*(?![A-Za-z0-9_])"
)
_CALL_REFERENCE_RE = re.compile(
    r"(?<![A-Za-z0-9_])(?P<name>[A-Za-z_][A-Za-z0-9_]*)(?=\s*\()"
)
_SNAKE_CASE_REFERENCE_RE = re.compile(r"[a-z_][a-z0-9_]*")
_QUOTED_SPAN_RE = re.compile(
    r'"(?:\\.|[^"\\\r\n])*"|\'(?:\\.|[^\'\\\r\n])*\''
)


def _decode_benign_hex_text(value: str) -> str | None:
    """Decode even-length plain hex that maps to printable text, else None."""
    text = str(value or "")
    if len(text) < 4 or len(text) % 2:
        return None
    if any(ch not in _HEX_DIGITS for ch in text):
        return None
    try:
        raw = bytes.fromhex(text)
        decoded = raw.decode("utf-8")
    except (ValueError, UnicodeDecodeError):
        return None
    if not decoded:
        return None
    if any(
        (ord(ch) < 32 and ch not in "\t\r\n") or ord(ch) == 127
        for ch in decoded
    ):
        return None
    return decoded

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
    (?<![A-Za-z0-9_.-])
    (?P<keyword>[A-Za-z_][A-Za-z0-9_.-]{1,63})
    (?![A-Za-z0-9_.-])
    [ \t]*[:=][ \t]*
    (?:
        "(?P<dquoted>[^"\r\n]{6,})"
      | '(?P<squoted>[^'\r\n]{6,})'
      | (?P<value>[^\s"',;<>()\[\]{}]{6,})
    )
    """
)
_YAML_BLOCK_HEADER_RE = re.compile(
    r"^[ \t]*[A-Za-z0-9_.-]+[ \t]*:[ \t]*(?:\||>)[+-]?[ \t]*(?:#.*)?$"
)
_TOML_MULTILINE_HEADER_RE = re.compile(
    r'^[ \t]*[A-Za-z0-9_.-]+[ \t]*=[ \t]*(?P<quote>"""|\'\'\')(?P<rest>.*)$'
)
_BLOCK_TOKEN_RE = re.compile(
    r"(?<![A-Za-z0-9_./+=-])[A-Za-z0-9_./+=-]{6,}(?![A-Za-z0-9_./+=-])"
)
_LOW_TOKEN_ALLOWED_RE = re.compile(r"[A-Za-z0-9_./+=-]{12,128}")
_TOKEN_ALLOWED_RE = re.compile(r"[A-Za-z0-9_./+=-]{12,256}")
_PATH_TAIL_EXT_RE = re.compile(r"\.[A-Za-z0-9]{1,8}(?:$|[?#])")


def _looks_like_path_value(value: str) -> bool:
    text = str(value or "").strip()
    if not text:
        return False
    if text.startswith(("/", "./", "../", "~/", "\\\\")):
        return True
    if "\\" in text:
        return True
    if len(text) >= 3 and text[0].isalpha() and text[1] == ":" and text[2] in "/\\":
        return True
    has_dot = "." in text
    has_slash = "/" in text
    if not has_dot and not has_slash:
        return False
    if has_dot and _PATHLIKE_VALUE_RE.fullmatch(text) is not None:
        return True
    if has_slash and _PATH_TAIL_EXT_RE.search(text) is not None:
        return True
    return False


def _is_safe_literal_token(token: str) -> bool:
    text = str(token or "").strip().rstrip(".,;:")
    if not text:
        return True
    first = text[0]
    if first in "$%":
        return True
    if first == "{" and text.startswith(("{env:", "{auth:", "{{")):
        return True
    if first == "$" and text.startswith("${"):
        return True
    length = len(text)
    if _SAFE_SESSION_ID_RE.fullmatch(text):
        return True
    if length == 36 and _SAFE_UUID_RE.fullmatch(text):
        return True
    if length == 40 and _SAFE_SHA40_RE.fullmatch(text):
        return True
    if first.isdigit() and length >= 10 and _SAFE_TIMESTAMP_RE.fullmatch(text):
        return True
    if _looks_like_path_value(text):
        return True
    return False


def _looks_like_low_entropy_token(value: str) -> bool:
    text = str(value or "").strip()
    if len(text) < 12 or len(text) > 128:
        return False
    if _LOW_TOKEN_ALLOWED_RE.fullmatch(text) is None:
        return False
    if _looks_like_path_value(text) or _is_safe_literal_token(text):
        return False
    if text.lower() in _KEYWORD_STOPVALUES:
        return False
    if text.startswith(_KEYWORD_STOP_PREFIXES):
        return False
    unique = len(set(text))
    if unique <= 2:
        return True
    if unique < 4:
        return False
    letters = 0
    digits = 0
    for ch in text:
        if ch.isalpha():
            letters += 1
        elif ch.isdigit():
            digits += 1
    if letters < 2 or digits < 2:
        return False
    if unique <= 13:
        return True
    return shannon_entropy(text) < 3.8


def _is_reference_like_value(value: str, following: str = "") -> bool:
    """Return True when a right-hand value is a code reference, not a literal.

    Python keywords (e.g. ``lambda``), dotted attribute chains
    (``obj.attr`` / ``plan.api_key``), call/index callees and snake_case
    identifier names are references.  Redacting them only because the left
    side looks sensitive destroys context without protecting a secret.
    Quoted literals and high-entropy/low-entropy token-like values are still
    handled by the callers.
    """
    text = str(value or "").strip().rstrip(".,;:")
    if not text:
        return False
    if following in {"(", "["}:
        return True
    if _PYTHON_KEYWORD_RE.fullmatch(text):
        return True
    if _ATTRIBUTE_REFERENCE_RE.fullmatch(text):
        return True
    if _SNAKE_CASE_REFERENCE_RE.fullmatch(text):
        if len(set(text)) <= 2:
            return False
        if any(ch.isdigit() for ch in text) and "_" not in text:
            return False
        if _looks_like_low_entropy_token(text):
            return False
        return True
    return False


def _looks_like_token_candidate(value: str) -> bool:
    """Broader token-like predicate used for decoded values/blocks.

    Unlike :func:`_looks_like_low_entropy_token` this also recognizes
    high-entropy random tokens (so hex/base64 decoding can flag them), while
    still rejecting prose, paths, IDs, timestamps and references.
    """
    text = str(value or "").strip()
    if len(text) < 12 or len(text) > 256:
        return False
    if _TOKEN_ALLOWED_RE.fullmatch(text) is None:
        return False
    if _looks_like_path_value(text) or _is_safe_literal_token(text):
        return False
    if text.lower() in _KEYWORD_STOPVALUES:
        return False
    if text.startswith(_KEYWORD_STOP_PREFIXES):
        return False
    if _looks_like_low_entropy_token(text):
        return True
    return shannon_entropy(text) >= 4.0 or len(set(text)) <= 2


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
    safe_spans: list[tuple[int, int]] | None = None,
) -> None:
    raw = text[start:end]
    if ":" not in raw:
        return
    decoded, local_map = _json_unescape_with_map(raw)
    if span_map is None:
        child_map = [start + offset for offset in local_map]
    else:
        child_map = [span_map[start + offset] for offset in local_map]
    _scan_json_layer(decoded, candidates, child_map, safe_spans)


def _map_span(
    start: int,
    end: int,
    span_map: list[int] | None,
) -> tuple[int, int]:
    if span_map is not None:
        start = span_map[start]
        end = span_map[end]
    return start, end


def _scan_json_layer(
    text: str,
    candidates: list[tuple[int, int, int]],
    span_map: list[int] | None = None,
    safe_spans: list[tuple[int, int]] | None = None,
) -> None:
    """Scan one JSON layer in a single pass with a container stack."""
    n = len(text)
    if n == 0:
        return
    # Frame: [container_kind, inside_sensitive, pending_sensitive,
    #         inside_safe, pending_safe, inside_neutral, pending_neutral]
    stack: list[list[object]] = [["root", False, False, False, False, False, False]]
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
                key_sensitive = bool(key_text and _is_sensitive_json_key(key_text))
                normalized_key = _normalize_json_key(key_text) if key_text else ""
                key_neutral = bool(
                    not key_sensitive and normalized_key in _NEUTRAL_REDACT_KEYS
                )
                if frame[3]:
                    # Values nested under a safe parent stay safe unless they
                    # are assigned to an explicitly sensitive key.
                    frame[2] = key_sensitive
                    frame[4] = bool(not key_sensitive)
                    frame[6] = False
                else:
                    frame[2] = key_sensitive
                    frame[4] = bool(not key_sensitive and not key_neutral)
                    frame[6] = key_neutral
                i = after
                continue
            sensitive = bool(frame[1] or frame[2])
            safe = bool((frame[3] or frame[4]) and not sensitive and not (frame[5] or frame[6]))
            neutral = bool(frame[5] or frame[6])
            frame[2] = False
            frame[4] = False
            frame[6] = False
            if sensitive:
                _append_json_value_candidate(candidates, text, start, end, span_map)
            elif neutral:
                value = text[start:end]
                if _looks_like_low_entropy_token(value):
                    mapped = _map_span(start, end, span_map)
                    if mapped[1] > mapped[0]:
                        candidates.append((mapped[0], mapped[1], 2))
                else:
                    _scan_embedded_json_string(
                        text, start, end, candidates, span_map, safe_spans
                    )
            elif safe:
                if safe_spans is not None:
                    mapped = _map_span(start, end, span_map)
                    if mapped[1] > mapped[0]:
                        safe_spans.append(mapped)
                _scan_embedded_json_string(
                    text, start, end, candidates, span_map, safe_spans
                )
            else:
                _scan_embedded_json_string(
                    text, start, end, candidates, span_map, safe_spans
                )
            i = after
            continue
        if ch in "{[":
            frame = stack[-1]
            sensitive = bool(frame[1] or frame[2])
            neutral = bool((frame[5] or frame[6]) and not sensitive)
            safe = bool(
                (frame[3] or frame[4])
                and not sensitive
                and not neutral
            )
            frame[2] = False
            frame[4] = False
            frame[6] = False
            stack.append([ch, sensitive, False, safe, False, neutral, False])
            i += 1
            continue
        if ch in "}]":
            if len(stack) > 1:
                stack.pop()
            else:
                stack[-1][2] = False
                stack[-1][4] = False
                stack[-1][6] = False
            i += 1
            continue
        if ch == ",":
            stack[-1][2] = False
            stack[-1][4] = False
            stack[-1][6] = False
            i += 1
            continue
        if ch == ":" or ch.isspace():
            i += 1
            continue
        stack[-1][2] = False
        stack[-1][4] = False
        stack[-1][6] = False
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
    text: str,
    candidates: list[tuple[int, int, int]],
    safe_spans: list[tuple[int, int]] | None = None,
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
        _scan_json_layer(decoded, candidates, raw_map, safe_spans)
    else:
        _scan_json_layer(text, candidates, None, safe_spans)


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
    normalized = str(origin).replace("\\", "/")
    parts = [part for part in normalized.split("/") if part]
    if not parts:
        return False
    basename = parts[-1].lower()
    if basename in _SENSITIVE_ORIGIN_NAMES:
        return True
    if basename.startswith(".env"):
        return True
    if len(parts) >= 2 and parts[-2].lower() == ".git" and basename == "config":
        return True
    if any(part.lower() == ".delta_harness" for part in parts):
        return True
    try:
        from delta_harness.tools.path_guard import sensitive_name_kind

        return sensitive_name_kind(basename, path_parts=parts) is not None
    except Exception:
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


def _decode_html_entities_with_maps(
    text: str,
) -> tuple[str, list[int], list[int]] | None:
    if "&#" not in text:
        return None
    decoded: list[str] = []
    starts: list[int] = []
    ends: list[int] = []
    changed = False
    index = 0
    length = len(text)
    while index < length:
        ch = text[index]
        if ch == "&":
            match = _NUMERIC_ENTITY_RE.match(text, index)
            if match is not None:
                entity = match.group(0)
                body = entity[2:].rstrip(";")
                try:
                    decoded_char = chr(
                        int(body[1:], 16)
                        if body[:1] in {"x", "X"}
                        else int(body, 10)
                    )
                except (ValueError, OverflowError):
                    decoded_char = None
                if decoded_char is not None:
                    decoded.append(decoded_char)
                    starts.append(index)
                    ends.append(match.end())
                    changed = True
                    index = match.end()
                    continue
        decoded.append(ch)
        starts.append(index)
        ends.append(index + 1)
        index += 1
    if not changed:
        return None
    return "".join(decoded), starts, ends


def _merge_spans(spans: Sequence[tuple[int, int]]) -> list[tuple[int, int]]:
    if not spans:
        return []
    ordered = sorted(spans)
    merged: list[tuple[int, int]] = []
    for start, end in ordered:
        if merged and start <= merged[-1][1]:
            if end > merged[-1][1]:
                merged[-1] = (merged[-1][0], end)
        else:
            merged.append((start, end))
    return merged


def _safe_literal_spans(text: str) -> list[tuple[int, int]]:
    spans: list[tuple[int, int]] = []
    if "${" in text:
        spans.extend(
            (match.start(), match.end())
            for match in _REFERENCE_SPAN_RES[0].finditer(text)
        )
    if "{{" in text:
        spans.extend(
            (match.start(), match.end())
            for match in _REFERENCE_SPAN_RES[1].finditer(text)
        )
    if "{" in text:
        spans.extend(
            (match.start(), match.end())
            for match in _REFERENCE_SPAN_RES[2].finditer(text)
        )
    if "$" in text:
        spans.extend(
            (match.start(), match.end())
            for match in _REFERENCE_SPAN_RES[3].finditer(text)
        )
    for pattern in (_SAFE_UUID_RE, _SAFE_SHA40_RE, _SAFE_TIMESTAMP_RE):
        spans.extend((match.start(), match.end()) for match in pattern.finditer(text))
    if _UNTRUSTED_MARKER_KEY in text:
        spans.extend(
            (match.start(), match.end())
            for match in _UNTRUSTED_MARKER_RE.finditer(text)
        )
    lowered = text.lower()
    if (":" in text or "=" in text) and any(
        marker in lowered
        for marker in ("sha", "md5", "hash", "digest", "checksum")
    ):
        spans.extend(
            match.span("value") for match in _SAFE_HASH_LABEL_RE.finditer(text)
        )
    if (":" in text or "=" in text) and ("id" in lowered or "uuid" in lowered):
        spans.extend(
            match.span("value") for match in _SAFE_ID_LABEL_RE.finditer(text)
        )
    if "usr_" in lowered or "order-" in lowered:
        spans.extend(
            match.span() for match in _SAFE_PLAIN_ID_RE.finditer(text)
        )
    if "S-" in text:
        spans.extend(
            match.span() for match in _SAFE_SESSION_ID_RE.finditer(text)
        )
    if "/" in text or "\\" in text:
        spans.extend(
            match.span() for match in _HEX_DIR_SAFE_RE.finditer(text)
        )
    reference_spans: list[tuple[int, int]] = []
    if any(word in text for word in _SAFE_KEYWORD_SPAN_WORDS):
        reference_spans.extend(
            match.span() for match in _SAFE_KEYWORD_SPAN_RE.finditer(text)
        )
    if "." in text:
        for match in _ATTRIBUTE_REFERENCE_RE.finditer(text):
            candidate = match.group(0)
            if _looks_like_path_value(candidate):
                continue
            if any(
                len(segment) > 32
                or _looks_like_token_candidate(segment)
                or _HEX_CANDIDATE_RE.search(segment) is not None
                for segment in candidate.split(".")
            ):
                continue
            reference_spans.append(match.span())
    if "(" in text:
        reference_spans.extend(
            match.span("name") for match in _CALL_REFERENCE_RE.finditer(text)
        )
    if reference_spans:
        if '"' in text or "'" in text:
            quoted_spans = _merge_spans(
                [match.span() for match in _QUOTED_SPAN_RE.finditer(text)]
            )
            reference_spans = [
                span
                for span in reference_spans
                if not _spans_overlap(span[0], span[1], quoted_spans)
            ]
        spans.extend(reference_spans)
    return _merge_spans(spans)


def _spans_overlap(
    start: int, end: int, spans: Sequence[tuple[int, int]]
) -> bool:
    if not spans:
        return False
    # Callers pass sorted, merged safe spans (see _safe_literal_spans).
    index = bisect.bisect_left(spans, (end,)) - 1
    if index < 0:
        return False
    span_start, span_end = spans[index]
    return span_start < end and span_end > start


def _low_token_spans(text: str) -> list[tuple[int, int, int]]:
    spans: list[tuple[int, int, int]] = []
    for match in _BLOCK_TOKEN_RE.finditer(text):
        token = match.group(0)
        if _looks_like_low_entropy_token(token):
            spans.append((match.start(), match.end(), 2))
    return spans


def _collect_block_scalar_candidates(text: str) -> list[tuple[int, int, int]]:
    """Collect token-like low-entropy values inside YAML/TOML block scalars."""
    candidates: list[tuple[int, int, int]] = []
    if (
        "|" not in text
        and ">" not in text
        and '"""' not in text
        and "'''" not in text
    ):
        return candidates
    lines = text.splitlines(keepends=True)
    offset = 0
    line_info: list[tuple[int, str, int]] = []
    for raw_line in lines:
        stripped_newline = raw_line.rstrip("\r\n")
        line_info.append((offset, stripped_newline, offset + len(raw_line)))
        offset += len(raw_line)

    def scan_block_lines(start_index: int, end_index: int) -> None:
        for line_start, line_text, _line_end in line_info[start_index:end_index]:
            for match in _BLOCK_TOKEN_RE.finditer(line_text):
                token = match.group(0)
                if _looks_like_low_entropy_token(token):
                    candidates.append(
                        (
                            line_start + match.start(),
                            line_start + match.end(),
                            2,
                        )
                    )

    index = 0
    while index < len(line_info):
        line_start, line_text, _line_end = line_info[index]
        if _YAML_BLOCK_HEADER_RE.match(line_text):
            header_indent = len(line_text) - len(line_text.lstrip(" \t"))
            block_start = index + 1
            end = block_start
            while end < len(line_info):
                _, candidate_line, _ = line_info[end]
                if not candidate_line.strip():
                    end += 1
                    continue
                indent = len(candidate_line) - len(candidate_line.lstrip(" \t"))
                if indent <= header_indent:
                    break
                end += 1
            scan_block_lines(block_start, end)
            index = end
            continue
        toml_match = _TOML_MULTILINE_HEADER_RE.match(line_text)
        if toml_match is not None:
            quote = toml_match.group("quote")
            rest = toml_match.group("rest")
            rest_start = toml_match.start("rest")
            if quote in rest:
                content_end = rest.index(quote)
                content = rest[:content_end]
                content_offset = line_start + rest_start
                for match in _BLOCK_TOKEN_RE.finditer(content):
                    token = match.group(0)
                    if _looks_like_low_entropy_token(token):
                        candidates.append(
                            (
                                content_offset + match.start(),
                                content_offset + match.end(),
                                2,
                            )
                        )
                index += 1
                continue
            if rest.strip():
                content_offset = line_start + rest_start
                for match in _BLOCK_TOKEN_RE.finditer(rest):
                    token = match.group(0)
                    if _looks_like_low_entropy_token(token):
                        candidates.append(
                            (
                                content_offset + match.start(),
                                content_offset + match.end(),
                                2,
                            )
                        )
            end = index + 1
            while end < len(line_info):
                _, candidate_line, _ = line_info[end]
                if quote in candidate_line:
                    before = candidate_line[: candidate_line.index(quote)]
                    content_pos = line_info[end][0]
                    for match in _BLOCK_TOKEN_RE.finditer(before):
                        token = match.group(0)
                        if _looks_like_low_entropy_token(token):
                            candidates.append(
                                (
                                    content_pos + match.start(),
                                    content_pos + match.end(),
                                    2,
                                )
                            )
                    break
                end += 1
            scan_block_lines(index + 1, end)
            index = end + 1
            continue
        index += 1
    return candidates


def _compacted_whitespace_view(
    text: str,
) -> tuple[str, list[int]]:
    compacted: list[str] = []
    mapping: list[int] = []
    for index, char in enumerate(text):
        if char.isspace() or char in _ZERO_WIDTH_CHARS:
            continue
        compacted.append(char)
        mapping.append(index)
    return "".join(compacted), mapping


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
        hex_unique_floor = 2 ** self._hex_entropy_min
        for match in _HEX_CANDIDATE_RE.finditer(text):
            value = match.group(0)
            if len(value) < self._hex_min_length:
                continue
            if self.is_allowlisted(value):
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
            if _SAFE_SHA40_RE.fullmatch(value) or _SAFE_TIMESTAMP_RE.fullmatch(value):
                continue
            if (
                match.start() >= 2
                and text[match.start() - 2 : match.start()] == "S-"
                and _SAFE_SESSION_ID_RE.fullmatch(
                    "S-" + value
                )
            ):
                continue
            # Max entropy is log2(unique); cheap prefilter for low-variety runs.
            if len(set(value)) < hex_unique_floor:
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
            if _is_safe_literal_token(raw_value) or self.is_allowlisted(raw_value):
                continue
            if (
                length == 32
                and match.start() >= 4
                and text[match.start() - 4 : match.start()].lower() == "req-"
            ):
                continue
            unique = len(set(raw_value))
            if length <= 22:
                # 16-22 char tokens are common real API-key lengths.  Accept
                # high-ish entropy candidates with mixed character classes,
                # while keeping ordinary English words (lower entropy) safe.
                low_floor = min(self._base64_entropy_min, 3.95)
                if unique < math.ceil(2 ** low_floor):
                    continue
                has_lower = any(ch.islower() for ch in raw_value)
                has_upper = any(ch.isupper() for ch in raw_value)
                has_digit = any(ch.isdigit() for ch in raw_value)
                classes = int(has_lower) + int(has_upper) + int(has_digit)
                if classes < 3 and unique < math.ceil(2 ** 4.20):
                    continue
                entropy = shannon_entropy(raw_value)
                if entropy < low_floor:
                    continue
                if classes < 3 and entropy < 4.20:
                    continue
            else:
                # Smooth the old 22_23 boundary jump: 24+ char lower/digit
                # tokens with ~4.39 entropy are realistic keys, while
                # ALLCAPS_WITH_UNDERSCORES constants and prose stay below the
                # 4.30 floor.  Case-only high-entropy tokens (all-lower or
                # all-upper) are real secrets too; uppercase values without
                # underscores use a lower floor (random uppercase keys around
                # ~3.8 entropy) while ALLCAPS_WITH_UNDERSCORES stays excluded.
                has_lower = any(ch.islower() for ch in raw_value)
                has_upper = any(ch.isupper() for ch in raw_value)
                has_digit = any(ch.isdigit() for ch in raw_value)
                all_upper_alpha = (
                    has_upper
                    and not has_lower
                    and not has_digit
                    and "_" not in raw_value
                    and raw_value.isalpha()
                )
                if all_upper_alpha:
                    min_entropy = min(self._base64_entropy_min, 3.50)
                else:
                    min_entropy = min(self._base64_entropy_min, 4.30)
                if unique < math.ceil(2 ** min_entropy):
                    continue
                entropy = shannon_entropy(raw_value)
                if entropy < min_entropy:
                    continue
                if has_upper and not has_lower and not has_digit and "_" in raw_value:
                    continue
            spans.append((match.start(), match.end(), 1))
        return spans

    def _decoded_text_sensitive(self, decoded: str) -> bool:
        if not decoded or len(decoded) > 4096:
            return False
        if self._secrets:
            lowered = decoded.lower()
            for secret in self._secrets.values():
                if not secret:
                    continue
                if secret.lower() in lowered:
                    return True
                if _registered_secret_pattern(secret).search(decoded):
                    return True
        if self._prefix_spans(decoded) or self._entropy_spans(decoded):
            return True
        for match in _BLOCK_TOKEN_RE.finditer(decoded):
            token = match.group(0)
            if _looks_like_token_candidate(token):
                return True
        return False

    def _encoded_spans(
        self,
        text: str,
        safe_spans: Sequence[tuple[int, int]] | None = None,
    ) -> list[tuple[int, int, int]]:
        spans: list[tuple[int, int, int]] = []
        local_safe = safe_spans
        for match in _HEX_RUN_RE.finditer(text):
            if local_safe is None:
                local_safe = _safe_literal_spans(text)
            if _spans_overlap(match.start(), match.end(), local_safe):
                continue
            raw = re.sub(r"(?i)0x", "", match.group(0).strip())
            digits = re.sub(r"[^0-9A-Fa-f]", "", raw)
            if len(digits) < 16 or len(digits) % 2:
                continue
            try:
                decoded_bytes = bytes.fromhex(digits)
                decoded = decoded_bytes.decode("utf-8")
            except (ValueError, UnicodeDecodeError):
                continue
            if any(ord(ch) < 32 and ch not in "\t\r\n" for ch in decoded):
                continue
            if self._decoded_text_sensitive(decoded):
                spans.append((match.start(), match.end(), 5))
        for match in _BASE64_CANDIDATE_RE.finditer(text):
            if safe_spans is None:
                if local_safe is None:
                    local_safe = _safe_literal_spans(text)
                safe_spans = local_safe
            if _spans_overlap(match.start(), match.end(), safe_spans):
                continue
            raw = match.group(0).rstrip("=")
            if len(raw) < 16:
                continue
            if _is_safe_literal_token(raw) or self.is_allowlisted(raw):
                continue
            normalized = raw.replace("-", "+").replace("_", "/")
            normalized += "=" * ((-len(normalized)) % 4)
            try:
                decoded_bytes = base64.b64decode(normalized, validate=True)
                decoded = decoded_bytes.decode("utf-8")
            except (ValueError, UnicodeDecodeError):
                continue
            if any(ord(ch) < 32 and ch not in "\t\r\n" for ch in decoded):
                continue
            if self._decoded_text_sensitive(decoded):
                spans.append((match.start(), match.end(), 5))
        return spans

    def _split_spans(
        self,
        text: str,
        safe_spans: Sequence[tuple[int, int]] | None = None,
    ) -> list[tuple[int, int, int]]:
        """Detect secrets split by whitespace/zero-width separators.

        A candidate only survives when every contiguous non-separator run is
        at most 6 chars and there are at least two separators.  Scanning
        maximal runs of such short chunks avoids compacting the entire
        document (and avoids high-entropy false candidates in normal logs).
        """
        spans: list[tuple[int, int, int]] = []
        if len(text) < 16:
            return spans
        # Cheap prefilter: a candidate needs >= _SPLIT_MIN_COMPACTED chars
        # compacted from consecutive short chunks (or a shorter run containing
        # a prefix marker).  str.split() is C-level and avoids regex scans on
        # ordinary log text with no split candidate.
        translated = text.translate(_ZERO_WIDTH_TRANS)
        run_parts: list[str] = []
        run_length = 0
        has_candidate_run = False

        def check_run(parts: list[str], length: int) -> bool:
            if length >= _SPLIT_MIN_COMPACTED:
                return True
            if length >= 7:
                compacted_run = "".join(parts)
                return _PREFIX_ANY_MARKER_RE.search(compacted_run) is not None
            return False

        for token in translated.split():
            if len(token) <= 6:
                run_parts.append(token)
                run_length += len(token)
                if run_length >= _SPLIT_MIN_COMPACTED:
                    has_candidate_run = True
                    break
            else:
                if run_parts and check_run(run_parts, run_length):
                    has_candidate_run = True
                    break
                run_parts = []
                run_length = 0
        if not has_candidate_run and run_parts:
            has_candidate_run = check_run(run_parts, run_length)
        if not has_candidate_run:
            return spans
        safe_cache = safe_spans

        def process_run(run: list[tuple[int, str]]) -> None:
            nonlocal safe_cache
            if len(run) < 2:
                return
            compacted = "".join(chunk for _raw_start, chunk in run)
            if len(compacted) < 7:
                return
            candidates: list[tuple[int, int, int]] = []
            if _PREFIX_ANY_MARKER_RE.search(compacted) is not None:
                candidates.extend(self._prefix_spans(compacted))
            if len(compacted) >= 16:
                candidates.extend(self._entropy_spans(compacted))
            if not candidates:
                return
            cumulative: list[int] = []
            position = 0
            for _raw_start, chunk in run:
                cumulative.append(position)
                position += len(chunk)
            for start, end, priority in candidates:
                if start >= len(compacted) or end <= start:
                    continue
                chunk_index = bisect.bisect_right(cumulative, start) - 1
                if chunk_index < 0:
                    continue
                raw_start = run[chunk_index][0] + (start - cumulative[chunk_index])
                end_index = bisect.bisect_right(cumulative, end - 1) - 1
                if end_index < chunk_index:
                    continue
                raw_end = (
                    run[end_index][0]
                    + ((end - 1) - cumulative[end_index])
                    + 1
                )
                if safe_cache is None:
                    safe_cache = _safe_literal_spans(text)
                if _spans_overlap(raw_start, raw_end, safe_cache):
                    continue
                original = text[raw_start:raw_end]
                separator_count = 0
                max_run = 0
                current_run = 0
                for char in original:
                    if char.isspace() or char in _ZERO_WIDTH_CHARS:
                        separator_count += 1
                        current_run = 0
                        continue
                    current_run += 1
                    if current_run > max_run:
                        max_run = current_run
                if separator_count < 2 or max_run > 6:
                    continue
                spans.append((raw_start, raw_end, priority))

        run: list[tuple[int, str]] = []
        previous_end = -1
        for match in _SPLIT_CHUNK_RE.finditer(text):
            chunk = match.group(0)
            if previous_end >= 0:
                gap = text[previous_end : match.start()]
                if _SPLIT_SEPARATOR_ONLY_RE.fullmatch(gap) is None:
                    if len(run) >= 2:
                        process_run(run)
                    run = []
            run.append((match.start(), chunk))
            previous_end = match.end()
        if len(run) >= 2:
            process_run(run)
        return spans

    def _register_mapped_decoded_spans(
        self,
        decoded: str,
        starts: Sequence[int],
        ends: Sequence[int],
        candidates: list[tuple[int, int, int]],
        safe_spans: Sequence[tuple[int, int]],
    ) -> None:
        if not decoded or not starts:
            return
        decoded_spans = (
            self._prefix_spans(decoded)
            + self._entropy_spans(decoded)
            + _low_token_spans(decoded)
        )
        for start, end, priority in decoded_spans:
            if start >= len(starts) or end <= start:
                continue
            raw_start = starts[start]
            raw_end = ends[min(end - 1, len(ends) - 1)]
            if raw_end <= raw_start:
                continue
            # Only spans that actually contain a decoded escape are new
            # findings.  Plain ASCII tokens elsewhere in the same document
            # were already scanned on the raw text; flagging them here would
            # over-redact structural JSON keys/prose merely because some
            # unrelated string in the document contained \\ or \u escapes.
            if raw_end - raw_start == end - start:
                continue
            if _spans_overlap(raw_start, raw_end, safe_spans):
                continue
            candidates.append((raw_start, raw_end, priority))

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
        safe_spans: list[tuple[int, int]] | None = None

        def get_safe_spans() -> list[tuple[int, int]]:
            nonlocal safe_spans
            if safe_spans is None:
                safe_spans = _safe_literal_spans(cleaned)
            return safe_spans

        cleaned_lower = cleaned.lower()
        if (
            '"' in cleaned
            or "'" in cleaned
            or "\\u0022" in cleaned_lower
            or "\\u0027" in cleaned_lower
        ):
            _collect_json_candidates(cleaned, candidates, get_safe_spans())
            if safe_spans is not None:
                safe_spans = _merge_spans(safe_spans)

        # Also detect secrets written with Unicode/hex/percent escapes such as
        # ``\u0067hp_...`` or ``\u0073\u006b-...`` and map the redacted span
        # back to the raw escaped form so no prefix fragments remain.
        decoded = _decode_escapes_with_maps(cleaned)
        if decoded is not None:
            decoded_text, starts, ends = decoded
            self._register_mapped_decoded_spans(
                decoded_text, starts, ends, candidates, get_safe_spans()
            )
        html_decoded = _decode_html_entities_with_maps(cleaned)
        if html_decoded is not None:
            decoded_text, starts, ends = html_decoded
            self._register_mapped_decoded_spans(
                decoded_text, starts, ends, candidates, get_safe_spans()
            )
        candidates.extend(self._encoded_spans(cleaned, safe_spans))
        candidates.extend(self._split_spans(cleaned, safe_spans))
        for block_start, block_end, block_priority in _collect_block_scalar_candidates(
            cleaned
        ):
            if not _spans_overlap(block_start, block_end, get_safe_spans()):
                candidates.append((block_start, block_end, block_priority))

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
                quoted = True
                if match.group("dquoted") is not None:
                    start, end = match.span("dquoted")
                    value = match.group("dquoted")
                elif match.group("squoted") is not None:
                    start, end = match.span("squoted")
                    value = match.group("squoted")
                else:
                    quoted = False
                    start, end = match.span("value")
                    value = match.group("value")
                    if match.group("scheme") is not None:
                        start = match.start("scheme")
                following = cleaned[end : end + 1]
                if following in {"(", "["}:
                    continue
                if not quoted and _is_reference_like_value(value, following):
                    continue
                if value.lower() in _KEYWORD_STOPVALUES:
                    continue
                if value.startswith(_KEYWORD_STOP_PREFIXES):
                    continue
                if _looks_like_path_value(value):
                    continue
                if _spans_overlap(start, end, get_safe_spans()):
                    continue
                candidates.append((start, end, 2))

        if ascii_lower is None or any(
            stem in ascii_lower for stem in _KEYWORD_SPACE_STEMS
        ):
            for match in _KEYWORD_SPACE_RE.finditer(cleaned):
                if _is_safe_keyword_match(cleaned, match):
                    continue
                quoted = True
                if match.group("dquoted") is not None:
                    start, end = match.span("dquoted")
                    value = match.group("dquoted")
                elif match.group("squoted") is not None:
                    start, end = match.span("squoted")
                    value = match.group("squoted")
                else:
                    quoted = False
                    start, end = match.span("value")
                    value = match.group("value")
                if not quoted and _is_reference_like_value(
                    value, cleaned[end : end + 1]
                ):
                    continue
                if value.lower() in _KEYWORD_STOPVALUES:
                    continue
                if value.startswith(_KEYWORD_STOP_PREFIXES):
                    continue
                if _looks_like_path_value(value):
                    continue
                if _spans_overlap(start, end, get_safe_spans()):
                    continue
                candidates.append((start, end, 2))

        neutral_scan_needed = ascii_lower is None or ("=" in cleaned or ":" in cleaned)
        if neutral_scan_needed:
            for match in _NEUTRAL_ASSIGN_RE.finditer(cleaned):
                quoted = True
                if match.group("dquoted") is not None:
                    start, end = match.span("dquoted")
                    value = match.group("dquoted")
                elif match.group("squoted") is not None:
                    start, end = match.span("squoted")
                    value = match.group("squoted")
                else:
                    quoted = False
                    start, end = match.span("value")
                    value = match.group("value")
                if not quoted and _is_reference_like_value(
                    value, cleaned[end : end + 1]
                ):
                    continue
                keyword = _normalize_json_key(match.group("keyword") or "")
                if keyword in {
                    "hex",
                    "b64",
                    "base64",
                    "sha",
                    "sha1",
                    "sha256",
                    "sha512",
                    "hash",
                    "digest",
                    "commit",
                    "uuid",
                    "id",
                    "key",
                } or keyword.endswith(
                    (
                        "sha256",
                        "sha1",
                        "sha512",
                        "md5",
                        "hash",
                        "digest",
                        "checksum",
                        "uuid",
                        "timestamp",
                        "createdat",
                        "updatedat",
                        "size",
                        "count",
                        "bytes",
                    )
                ):
                    continue
                if not _looks_like_low_entropy_token(value):
                    continue
                decoded_hex = _decode_benign_hex_text(value)
                if (
                    decoded_hex is not None
                    and not self._decoded_text_sensitive(decoded_hex)
                ):
                    continue
                if _spans_overlap(start, end, get_safe_spans()):
                    continue
                candidates.append((start, end, 2))

        # Standalone low-entropy token-like values in free text (e.g.
        # ``notsecure123``) leak through context-only heuristics.  Skip pure
        # hex/base64 runs (hex is handled by entropy thresholds above) so
        # existing low-entropy digest controls stay untouched.
        if len(cleaned) >= 12:
            for match in _PLAIN_LOW_TOKEN_RE.finditer(cleaned):
                token = match.group(0)
                if token.isalpha():
                    # Homogeneous/repeated-letter filler (``x*24``) is common
                    # in source and logs; code/identifier-like alpha tokens
                    # are handled by entropy/prefix scans.  Only mixed
                    # letter+digit or low-variety alnum tokens belong here.
                    if len(set(token)) <= 2:
                        continue
                    if len(set(token)) > 2:
                        continue
                else:
                    unique = len(set(token))
                    if unique > 2:
                        letters = 0
                        digits = 0
                        for ch in token:
                            if ch.isalpha():
                                letters += 1
                            elif ch.isdigit():
                                digits += 1
                        if letters < 2 or digits < 2:
                            continue
                if not _looks_like_low_entropy_token(token):
                    continue
                if all(ch in _HEX_DIGITS for ch in token.rstrip("=")):
                    continue
                if _spans_overlap(match.start(), match.end(), get_safe_spans()):
                    continue
                candidates.append((match.start(), match.end(), 2))

        for start, end, priority in self._entropy_spans(cleaned):
            if not _spans_overlap(start, end, get_safe_spans()):
                candidates.append((start, end, priority))

        if _is_sensitive_origin(origin):
            safe_for_origin = get_safe_spans()
            for match in _STRICT_ORIGIN_TOKEN_RE.finditer(cleaned):
                start, end = match.span()
                while end > start and cleaned[end - 1] == ".":
                    end -= 1
                token = cleaned[start:end]
                if len(token) < 12 or self.is_allowlisted(token):
                    continue
                if _spans_overlap(start, end, safe_for_origin):
                    continue
                if (
                    _is_safe_literal_token(token)
                    or _looks_like_path_value(token)
                    or "/" in token
                    or "\\" in token
                ):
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
