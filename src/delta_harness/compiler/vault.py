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

PLACEHOLDER_RE = re.compile(r"\[SEC_\d{2,}\]")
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
    re.compile(r"(?<![A-Za-z0-9])sk-[A-Za-z0-9_-]{10,}(?![A-Za-z0-9_-])"),
    re.compile(r"(?<![A-Za-z0-9])AKIA[0-9A-Z]{16}(?![0-9A-Z])"),
    re.compile(
        r"(?<![A-Za-z0-9])eyJ[A-Za-z0-9_-]{10,}(?:\.[A-Za-z0-9_-]+){0,2}"
        r"(?![A-Za-z0-9_-])"
    ),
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
    (?<![A-Za-z0-9_])
    (?:api[_-]?key|apikey|access[_-]?key|secret[_-]?key|private[_-]?key|
       access[_-]?token|refresh[_-]?token|client[_-]?secret|
       auth(?:orization)?|token|secret|password|passwd|pwd|key)
    (?![A-Za-z0-9_])
    \s*[:=]\s*
    ["']?
    (?:(?:bearer|basic|token)\s+)?
    (?P<value>[A-Za-z0-9_\-\.~+/=]{6,})
    """
)

_KEYWORD_SPACE_RE = re.compile(
    r"""(?ix)
    (?<![A-Za-z0-9_])
    (?:api[_-]?key|apikey|access[_-]?token|auth(?:orization)?|token|secret|password)
    (?![A-Za-z0-9_])
    \s+
    (?P<value>[A-Za-z0-9_\-\.~+/=]{16,})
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
_JSON_KEY_CHARS = r"[A-Za-z0-9_.-]+"

_PLAIN_JSON_DOUBLE_KEY_RE = re.compile(
    rf'(?<!\\)"(?P<key>{_JSON_KEY_CHARS})"\s*:\s*'
)

_PLAIN_JSON_SINGLE_KEY_RE = re.compile(
    rf"(?<!\\)'(?P<key>{_JSON_KEY_CHARS})'\s*:\s*"
)

_ESCAPED_JSON_DOUBLE_KEY_RE = re.compile(
    rf'(?<!\\)(?P<esc>\\+)"(?P<key>{_JSON_KEY_CHARS})'
    r'(?<!\\)(?P=esc)"\s*:\s*'
)

_ESCAPED_JSON_SINGLE_KEY_RE = re.compile(
    rf"(?<!\\)(?P<esc>\\+)'(?P<key>{_JSON_KEY_CHARS})"
    r"(?<!\\)(?P=esc)'\s*:\s*"
)

_HEX_CANDIDATE_RE = re.compile(
    r"(?<![0-9A-Za-z])[0-9A-Fa-f]{16,}(?![0-9A-Za-z])"
)

_BASE64_CANDIDATE_RE = re.compile(
    r"(?<![A-Za-z0-9_\-+/])[A-Za-z0-9+/_-]{20,}={0,2}(?![A-Za-z0-9_\-+/])"
)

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


def _is_sensitive_json_key(key: str) -> bool:
    normalized = key.lower().replace("_", "").replace("-", "").replace(".", "")
    if normalized == "auth":
        return True
    return normalized.endswith(_JSON_SECRET_SUFFIXES)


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


def _plain_json_array_spans(text: str, pos: int) -> list[tuple[int, int]]:
    """Collect direct string-element content spans in the array at ``pos``."""
    if pos >= len(text) or text[pos] != "[":
        return []
    n = len(text)
    spans: list[tuple[int, int]] = []
    containers: list[str] = []
    i = pos
    while i < n:
        ch = text[i]
        if ch in ('"', "'"):
            parsed = _plain_json_string_span(text, i, ch)
            if parsed is None:
                i += 1
                continue
            start, end, after = parsed
            if containers and all(item == "[" for item in containers):
                j = after
                while j < n and text[j] in " \t\r\n":
                    j += 1
                if not (j < n and text[j] == ":"):
                    spans.append((start, end))
            i = after
            continue
        if ch in "[{":
            containers.append(ch)
        elif ch in "]}":
            if containers:
                containers.pop()
            if not containers:
                return spans
        i += 1
    return spans


def _escaped_json_string_span(
    text: str, pos: int, run_len: int, quote: str
) -> tuple[int, int, int] | None:
    """Like :func:`_plain_json_string_span` for JSON escaped inside a string."""
    prefix = "\\" * run_len + quote
    if not text.startswith(prefix, pos):
        return None
    content_start = pos + run_len + 1
    n = len(text)
    i = content_start
    while i < n:
        ch = text[i]
        if ch == quote:
            backslashes = 0
            j = i - 1
            while j >= content_start and text[j] == "\\":
                backslashes += 1
                j -= 1
            if backslashes == run_len:
                return content_start, i - run_len, i + 1
        elif ch in "\r\n":
            return None
        i += 1
    return None


def _escaped_json_array_spans(
    text: str, pos: int, run_len: int, quote: str
) -> list[tuple[int, int]]:
    """Collect direct escaped string-element spans inside an escaped array."""
    if pos >= len(text) or text[pos] != "[":
        return []
    n = len(text)
    prefix = "\\" * run_len + quote
    spans: list[tuple[int, int]] = []
    containers: list[str] = []
    i = pos
    while i < n:
        ch = text[i]
        if (
            ch == "\\"
            and text.startswith(prefix, i)
            and (i == 0 or text[i - 1] != "\\")
        ):
            parsed = _escaped_json_string_span(text, i, run_len, quote)
            if parsed is None:
                i += 1
                continue
            start, end, after = parsed
            if containers and all(item == "[" for item in containers):
                j = after
                while j < n and text[j] in " \t\r\n":
                    j += 1
                if not (j < n and text[j] == ":"):
                    spans.append((start, end))
            i = after
            continue
        if ch in "[{":
            containers.append(ch)
        elif ch in "]}":
            if containers:
                containers.pop()
            if not containers:
                return spans
        i += 1
    return spans


def _append_json_value_candidate(
    candidates: list[tuple[int, int, int]], text: str, start: int, end: int
) -> None:
    if end <= start:
        return
    value = text[start:end]
    if value.lower() in _KEYWORD_STOPVALUES:
        return
    if value.startswith(_KEYWORD_STOP_PREFIXES):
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
        completed = subprocess.run(
            ["git", "-C", root_str, "rev-list", "--all"],
            capture_output=True,
            text=True,
            timeout=5,
            env=clean_env(),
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


def _canonical_path(path: str | os.PathLike[str]) -> str:
    raw = os.fspath(path)
    try:
        resolved = os.path.realpath(os.path.abspath(raw))
    except OSError:
        resolved = os.path.abspath(raw)
    return os.path.normcase(resolved)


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
        base64_min_length: int = 20,
        include_repo_git_shas: bool = True,
        include_lockfile_hashes: bool = True,
    ) -> None:
        self._secrets: dict[str, str] = {}
        self._placeholders: dict[str, str] = {}
        self._origins: dict[str, set[str]] = {}
        self._allowlist_exact: set[str] = set()
        self._allowlist_lower: set[str] = set()
        self._next_id = 1
        self.refresh_next_id()
        self._hex_entropy_min = redact_entropy_min_hex
        self._base64_entropy_min = redact_entropy_min_base64
        self._hex_min_length = hex_min_length
        self._base64_min_length = base64_min_length

        root = Path(repo_root).resolve() if repo_root is not None else Path.cwd().resolve()
        self._repo_root = root
        if include_repo_git_shas:
            for sha in _collect_git_shas(str(root)):
                self.allow_hash(sha)
        if include_lockfile_hashes:
            for digest in _collect_lockfile_hashes(str(root)):
                self.allow_hash(digest)
        for value in extra_allowlist:
            self.allow(value)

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

    # --- Scrubbing ---------------------------------------------------------

    def scrub(
        self,
        text: str,
        *,
        origin_path: str | os.PathLike[str] | None = None,
    ) -> ScrubbedText:
        """Strip ANSI codes, redact secrets, and return :class:`ScrubbedText`."""
        if not isinstance(text, str):
            raise TypeError("vault.scrub expects a str")
        cleaned = strip_ansi(text)
        origin = _canonical_path(origin_path) if origin_path is not None else None

        candidates: list[tuple[int, int, int]] = []  # (start, end, priority)

        for match in _CREDENTIAL_URL_RE.finditer(cleaned):
            candidates.append((match.start("password"), match.end("password"), 4))

        for pattern in _PREFIX_PATTERNS:
            for match in pattern.finditer(cleaned):
                candidates.append((match.start(), match.end(), 3))

        for match in _KEYWORD_ASSIGN_RE.finditer(cleaned):
            start, end = match.span("value")
            following = cleaned[end : end + 1]
            value = match.group("value")
            if following in {"(", "["}:
                continue
            if value.lower() in _KEYWORD_STOPVALUES:
                continue
            if value.startswith(_KEYWORD_STOP_PREFIXES):
                continue
            candidates.append((start, end, 2))

        for match in _KEYWORD_SPACE_RE.finditer(cleaned):
            start, end = match.span("value")
            value = match.group("value")
            if value.lower() in _KEYWORD_STOPVALUES:
                continue
            if value.startswith(_KEYWORD_STOP_PREFIXES):
                continue
            candidates.append((start, end, 2))

        if '"' in cleaned or "'" in cleaned:
            for pattern in (_PLAIN_JSON_DOUBLE_KEY_RE, _PLAIN_JSON_SINGLE_KEY_RE):
                for match in pattern.finditer(cleaned):
                    if not _is_sensitive_json_key(match.group("key")):
                        continue
                    pos = match.end()
                    if pos >= len(cleaned):
                        continue
                    value_char = cleaned[pos]
                    if value_char in ('"', "'"):
                        parsed = _plain_json_string_span(cleaned, pos, value_char)
                        if parsed is not None:
                            _append_json_value_candidate(
                                candidates, cleaned, parsed[0], parsed[1]
                            )
                    elif value_char == "[":
                        for start, end in _plain_json_array_spans(cleaned, pos):
                            _append_json_value_candidate(candidates, cleaned, start, end)
        if '\\"' in cleaned or "\\'" in cleaned:
            for pattern, quote in (
                (_ESCAPED_JSON_DOUBLE_KEY_RE, '"'),
                (_ESCAPED_JSON_SINGLE_KEY_RE, "'"),
            ):
                for match in pattern.finditer(cleaned):
                    if not _is_sensitive_json_key(match.group("key")):
                        continue
                    run_len = len(match.group("esc"))
                    pos = match.end()
                    if pos >= len(cleaned):
                        continue
                    if cleaned[pos] == "[":
                        for start, end in _escaped_json_array_spans(
                            cleaned, pos, run_len, quote
                        ):
                            _append_json_value_candidate(candidates, cleaned, start, end)
                    else:
                        parsed = _escaped_json_string_span(
                            cleaned, pos, run_len, quote
                        )
                        if parsed is not None:
                            _append_json_value_candidate(
                                candidates, cleaned, parsed[0], parsed[1]
                            )

        for match in _HEX_CANDIDATE_RE.finditer(cleaned):
            value = match.group(0)
            if len(value) < self._hex_min_length:
                continue
            if shannon_entropy(value) < self._hex_entropy_min:
                continue
            candidates.append((match.start(), match.end(), 1))

        for match in _BASE64_CANDIDATE_RE.finditer(cleaned):
            value = match.group(0)
            if len(value.rstrip("=")) < self._base64_min_length:
                continue
            if shannon_entropy(value.rstrip("=")) < self._base64_entropy_min:
                continue
            candidates.append((match.start(), match.end(), 1))

        # Earliest span wins; for equal start prefer priority then length.
        candidates.sort(key=lambda item: (item[0], -item[2], -(item[1] - item[0])))
        accepted: list[tuple[int, int]] = []
        cursor = -1
        for start, end, _priority in candidates:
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

    def _scrub_any(self, value: Any) -> Any:
        if isinstance(value, str):
            return self.scrub(value).text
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
