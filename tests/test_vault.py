"""Tests for the Local Token Vault and write-back de-tokenization guard."""

from __future__ import annotations

import json
import subprocess
import time
from pathlib import Path

import pytest

from delta_harness.compiler.vault import (
    LocalTokenVault,
    PLACEHOLDER_RE,
    ScrubbedText,
    WriteBackViolation,
    shannon_entropy,
    strip_ansi,
)

# Dummy secrets are assembled at runtime so no credential-shaped literal is
# committed to the repository.
GHP = "ghp_" + "A1b2C3d4E5f6G7h8I9j0K1l2M3n4O5p6Q7r8"
SK = "sk-" + "Z9y8X7w6V5u4T3s2R1q0P9o8N7m6"
AKIA = "AKIA" + "IOSFODNN7EXAMPLE"
JWT = "eyJ" + "hbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9." + "eyJzdWIiOiIxMjM0NTY3ODkwIn0." + "SflKxwRJSMeKKF2QT4fwpMeJf36POk6yJV_adQssw5c"


def make_vault(**kwargs) -> LocalTokenVault:
    defaults = dict(
        include_repo_git_shas=False,
        include_lockfile_hashes=False,
    )
    defaults.update(kwargs)
    return LocalTokenVault(**defaults)


@pytest.mark.parametrize("secret", [GHP, SK, AKIA, JWT])
def test_known_prefixes_are_redacted(secret: str) -> None:
    vault = make_vault()
    result = vault.scrub(f"value is {secret} ok")
    assert isinstance(result, ScrubbedText)
    assert secret not in result.text
    assert "[SEC_01]" in result.text
    assert secret not in str(result)


def test_scrubbed_text_cannot_be_constructed_directly() -> None:
    with pytest.raises(TypeError):
        ScrubbedText("plain")


def test_secret_split_by_ansi_codes_is_still_detected() -> None:
    vault = make_vault()
    split_secret = GHP[:8] + "\x1b[31m" + GHP[8:20] + "\x1b[0m" + GHP[20:]
    result = vault.scrub(f"leak: {split_secret}")
    assert GHP not in result.text
    assert "[SEC_01]" in result.text
    assert "\x1b[" not in result.text
    assert strip_ansi(split_secret) == GHP


def test_keyword_contexts_are_redacted() -> None:
    vault = make_vault()
    samples = [
        ("key=supersecretvalue123", "supersecretvalue123"),
        ("token=anotherSecretValue456", "anotherSecretValue456"),
        ("Authorization: Bearer abcdefghijklmnop1234", "abcdefghijklmnop1234"),
        ("password: hunter2hunter2", "hunter2hunter2"),
        ("api_key = 'my_api_value_001'", "my_api_value_001"),
    ]
    for text, raw in samples:
        result = vault.scrub(text)
        assert raw not in result.text, text
        assert PLACEHOLDER_RE.search(result.text), text


@pytest.mark.parametrize(
    ("text", "secret", "redacted_scheme"),
    [
        ("OPENAI_API_KEY=abcdefgh12345678", "abcdefgh12345678", None),
        ("_TOKEN=abcdefgh12345678", "abcdefgh12345678", None),
        ('password="p@ss!w0rd x"', "p@ss!w0rd x", None),
        ("api_key='p@ss!w0rd'", "p@ss!w0rd", None),
        ("token=abc!def12345678", "abc!def12345678", None),
        ("Authorization: Digest abcdefgh12345678", "abcdefgh12345678", "Digest"),
        ("Authorization: ApiKey abcdefgh12345678", "abcdefgh12345678", "ApiKey"),
        ('token "abcdefghijklmnop1234"', "abcdefghijklmnop1234", None),
    ],
)
def test_keyword_contexts_redact_punctuation_quotes_env_prefix_and_unknown_schemes(
    text: str, secret: str, redacted_scheme: str | None
) -> None:
    vault = make_vault()
    result = vault.scrub(text)
    assert secret not in result.text, text
    assert PLACEHOLDER_RE.search(result.text), text
    if redacted_scheme is not None:
        assert redacted_scheme not in result.text, text
        assert len(PLACEHOLDER_RE.findall(result.text)) == 1, result.text


@pytest.mark.parametrize(
    "key",
    [
        "token",
        "password",
        "api_key",
        "secret",
        "authorization",
        "access_token",
        "refresh_token",
        "client_secret",
        "passwd",
    ],
)
def test_json_quoted_sensitive_values_are_redacted(key: str) -> None:
    vault = make_vault()
    payload = json.dumps({key: "abcdefgh12345678"})
    result = vault.scrub(payload)
    assert "abcdefgh12345678" not in result.text
    parsed = json.loads(result.text)
    assert PLACEHOLDER_RE.fullmatch(parsed[key])


def test_json_escaped_quote_sensitive_value_is_redacted() -> None:
    vault = make_vault()
    inner = '{"token":"abcdefgh12345678"}'
    escaped = json.dumps(inner)
    assert '\\"token\\"' in escaped

    result = vault.scrub(escaped)
    assert "abcdefgh12345678" not in result.text
    decoded_inner = json.loads(result.text)
    parsed_inner = json.loads(decoded_inner)
    assert PLACEHOLDER_RE.fullmatch(parsed_inner["token"])


def test_json_usage_token_numbers_are_not_redacted() -> None:
    vault = make_vault()
    payload = json.dumps(
        {
            "max_tokens": 4096,
            "prompt_tokens": 12345,
            "completion_tokens": 678,
            "token": "abcdefgh12345678",
        }
    )
    result = vault.scrub(payload)
    parsed = json.loads(result.text)
    assert parsed["max_tokens"] == 4096
    assert parsed["prompt_tokens"] == 12345
    assert parsed["completion_tokens"] == 678
    assert "abcdefgh12345678" not in result.text
    assert PLACEHOLDER_RE.fullmatch(parsed["token"])


def test_json_plain_key_is_not_sensitive() -> None:
    vault = make_vault()
    for payload in ('{"key": "enter"}', '{"key":"user_id"}'):
        result = vault.scrub(payload)
        assert result.text == payload


@pytest.mark.parametrize(
    "key",
    ["session_token", "id_token", "aws_secret_access_key"],
)
def test_json_prefixed_sensitive_keys_are_redacted(key: str) -> None:
    vault = make_vault()
    payload = json.dumps({key: "abcdefgh12345678"})
    result = vault.scrub(payload)
    assert "abcdefgh12345678" not in result.text
    parsed = json.loads(result.text)
    assert PLACEHOLDER_RE.fullmatch(parsed[key])


def test_json_usage_token_keys_with_string_values_are_not_redacted() -> None:
    vault = make_vault()
    payload = json.dumps(
        {
            "max_tokens": "12345",
            "prompt_tokens": "23456",
            "completion_tokens": "34567",
        }
    )
    result = vault.scrub(payload)
    assert result.text == payload


@pytest.mark.parametrize(
    "key",
    [
        "NINE_ROUTER_API_KEY",
        "x-goog-api-key",
        "aws_private_key",
        "DJANGO_SECRET_KEY",
        "proxy-authorization",
        "set-cookie",
        "credentials",
        "credential",
        "passphrase",
        "cookie",
        "auth",
        "com.example.access_token",
    ],
)
def test_json_normalized_sensitive_key_names_are_redacted(key: str) -> None:
    vault = make_vault()
    payload = json.dumps({key: "abcdefgh12345678"})
    result = vault.scrub(payload)
    assert "abcdefgh12345678" not in result.text
    parsed = json.loads(result.text)
    assert PLACEHOLDER_RE.fullmatch(parsed[key])


@pytest.mark.parametrize(
    "key",
    [
        "key",
        "max_tokens",
        "prompt_tokens",
        "total_tokens",
        "sort_key",
        "primary_key",
        "cache_key",
        "public_key",
        "oauth",
        "token_type",
        "author",
    ],
)
def test_json_normalized_safe_key_names_are_not_redacted(key: str) -> None:
    vault = make_vault()
    payload = json.dumps({key: "abcdefgh12345678"})
    result = vault.scrub(payload)
    assert result.text == payload


def test_json_sensitive_array_values_are_redacted_and_valid() -> None:
    vault = make_vault()
    payload = json.dumps(
        {
            "api_key": ["abcdefgh12345678", "ijklmnop98765432"],
            "items": [{"set-cookie": ["qrstuvwx12345678"]}],
        }
    )
    result = vault.scrub(payload)
    assert "abcdefgh12345678" not in result.text
    assert "ijklmnop98765432" not in result.text
    assert "qrstuvwx12345678" not in result.text
    parsed = json.loads(result.text)
    assert all(PLACEHOLDER_RE.fullmatch(value) for value in parsed["api_key"])
    assert PLACEHOLDER_RE.fullmatch(parsed["items"][0]["set-cookie"][0])


def test_json_sensitive_array_redacts_nested_object_values_only() -> None:
    vault = make_vault()
    payload = json.dumps({"api_key": [{"key": "abcdefgh12345678"}]})
    result = vault.scrub(payload)
    assert "abcdefgh12345678" not in result.text
    assert '"key"' in result.text
    parsed = json.loads(result.text)
    assert PLACEHOLDER_RE.fullmatch(parsed["api_key"][0]["key"])


def test_json_sensitive_object_redacts_all_nested_string_values() -> None:
    vault = make_vault()
    payload = json.dumps(
        {
            "credentials": {
                "value": "abcdefgh12345678",
                "nested": {
                    "label": "ijklmnop98765432",
                    "items": ["qrstuvwx12345678", {"deep": "yzabcdef12345678"}],
                },
                "enabled": True,
                "count": 2,
            },
            "safe": {"value": "keepme12345678"},
        }
    )
    result = vault.scrub(payload)
    for secret in (
        "abcdefgh12345678",
        "ijklmnop98765432",
        "qrstuvwx12345678",
        "yzabcdef12345678",
    ):
        assert secret not in result.text
    assert "keepme12345678" in result.text
    assert '"credentials"' in result.text
    assert '"value"' in result.text
    parsed = json.loads(result.text)
    credentials = parsed["credentials"]
    assert PLACEHOLDER_RE.fullmatch(credentials["value"])
    assert PLACEHOLDER_RE.fullmatch(credentials["nested"]["label"])
    assert PLACEHOLDER_RE.fullmatch(credentials["nested"]["items"][0])
    assert PLACEHOLDER_RE.fullmatch(credentials["nested"]["items"][1]["deep"])
    assert credentials["enabled"] is True
    assert credentials["count"] == 2
    assert parsed["safe"]["value"] == "keepme12345678"


def test_json_sensitive_array_redacts_all_nested_string_values() -> None:
    vault = make_vault()
    payload = json.dumps(
        {
            "token": [
                {"v": "abcdefgh12345678"},
                {"nested": {"deep": ["ijklmnop98765432"]}},
            ],
            "safe": [{"v": "keepme12345678"}],
        }
    )
    result = vault.scrub(payload)
    assert "abcdefgh12345678" not in result.text
    assert "ijklmnop98765432" not in result.text
    assert "keepme12345678" in result.text
    assert '"v"' in result.text
    parsed = json.loads(result.text)
    assert PLACEHOLDER_RE.fullmatch(parsed["token"][0]["v"])
    assert PLACEHOLDER_RE.fullmatch(parsed["token"][1]["nested"]["deep"][0])
    assert parsed["safe"][0]["v"] == "keepme12345678"


@pytest.mark.parametrize("nesting", [1, 2])
def test_escaped_json_sensitive_object_redacts_nested_values(nesting: int) -> None:
    vault = make_vault()
    secret = "abcdefgh12345678"
    payload = json.dumps({"credentials": {"value": secret}})
    for _ in range(nesting):
        payload = json.dumps({"payload": payload})

    result = vault.scrub(payload)
    assert secret not in result.text
    decoded: object = json.loads(result.text)
    while isinstance(decoded, dict) and "payload" in decoded:
        decoded = json.loads(decoded["payload"])
    assert isinstance(decoded, dict)
    assert PLACEHOLDER_RE.fullmatch(decoded["credentials"]["value"])


@pytest.mark.parametrize("escaped", [False, True])
def test_unclosed_json_100kb_scrubs_in_under_two_seconds(escaped: bool) -> None:
    vault = make_vault()
    chunk = '"token":['
    count = 100_000 // len(chunk) + 1
    raw = chunk * count
    assert len(raw) >= 100_000
    if escaped:
        raw = json.dumps(raw)

    started = time.perf_counter()
    result = vault.scrub(raw)
    elapsed = time.perf_counter() - started
    assert elapsed < 2.0, f"scrub unclosed escaped={escaped} took {elapsed:.2f}s"
    assert result.text


@pytest.mark.parametrize("nesting", [1, 2])
def test_escaped_json_sensitive_array_values_are_redacted(nesting: int) -> None:
    vault = make_vault()
    secret = 'abc"def12345678'
    payload = json.dumps({"NINE_ROUTER_API_KEY": [secret]})
    for _ in range(nesting):
        payload = json.dumps({"payload": payload})

    result = vault.scrub(payload)
    assert "def12345678" not in result.text
    assert secret not in result.text
    decoded: object = json.loads(result.text)
    while isinstance(decoded, dict) and "payload" in decoded:
        decoded = json.loads(decoded["payload"])
    assert isinstance(decoded, dict)
    assert PLACEHOLDER_RE.fullmatch(decoded["NINE_ROUTER_API_KEY"][0])


@pytest.mark.parametrize("nesting", [1, 2])
def test_nested_json_password_with_escaped_quote_is_fully_redacted(
    nesting: int,
) -> None:
    vault = make_vault()
    secret = 'abc"def12345678'
    payload = json.dumps({"password": secret})
    for _ in range(nesting):
        payload = json.dumps({"payload": payload})

    result = vault.scrub(payload)
    assert "def12345678" not in result.text
    assert secret not in result.text
    decoded: object = json.loads(result.text)
    while isinstance(decoded, dict) and "payload" in decoded:
        decoded = json.loads(decoded["payload"])
    assert isinstance(decoded, dict)
    assert PLACEHOLDER_RE.fullmatch(decoded["password"])


def test_plain_repr_with_nested_json_string_is_redacted() -> None:
    vault = make_vault()
    secret = "abcdefgh12345678"
    payload = repr({"payload": json.dumps({"token": secret})})

    result = vault.scrub(payload)
    assert secret not in result.text
    assert PLACEHOLDER_RE.search(result.text)


def test_unicode_escaped_json_key_is_redacted() -> None:
    vault = make_vault()
    secret = "abcdefgh12345678"
    payload = '{"\\u0074oken": "' + secret + '"}'

    result = vault.scrub(payload)
    assert secret not in result.text
    parsed = json.loads(result.text)
    assert PLACEHOLDER_RE.fullmatch(parsed["token"])


@pytest.mark.parametrize("embedded", [False, True])
def test_unicode_escaped_json_quotes_are_redacted(embedded: bool) -> None:
    vault = make_vault()
    secret = "abcdefgh12345678"
    inner = '{\\u0022token\\u0022: \\u0022' + secret + '\\u0022}'
    payload = '{"payload": "' + inner + '"}' if embedded else inner

    result = vault.scrub(payload)
    assert secret not in result.text
    assert PLACEHOLDER_RE.search(result.text)


@pytest.mark.parametrize("nesting", [1, 2])
def test_nested_unicode_escaped_key_is_redacted(nesting: int) -> None:
    vault = make_vault()
    secret = "abcdefgh12345678"
    payload = '{"\\u0074oken": "' + secret + '"}'
    for _ in range(nesting):
        payload = json.dumps({"payload": payload})

    result = vault.scrub(payload)
    assert secret not in result.text
    decoded: object = json.loads(result.text)
    for _ in range(nesting):
        assert isinstance(decoded, dict)
        decoded = json.loads(decoded["payload"])
    assert isinstance(decoded, dict)
    assert PLACEHOLDER_RE.fullmatch(decoded["token"])


def test_hex_and_base64_entropy_detection() -> None:
    vault = make_vault()
    high_hex = "9f86d081884c7d659a2feaa0c55ad015a3bf4f1b2b0b822cd15d6c15b0f00a08"
    high_b64 = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/"
    assert shannon_entropy(high_hex) >= 3.0
    assert shannon_entropy(high_b64) >= 4.5

    result = vault.scrub(f"hex={high_hex} b64={high_b64}")
    assert high_hex not in result.text
    assert high_b64 not in result.text
    assert len(PLACEHOLDER_RE.findall(result.text)) == 2

    # Low-entropy runs are not treated as secrets.
    low_hex = "a" * 32
    low_b64 = "a" * 40
    clean = vault.scrub(f"hex={low_hex} b64={low_b64}")
    assert low_hex in clean.text
    assert low_b64 in clean.text
    assert not PLACEHOLDER_RE.search(clean.text)

    # Short tokens below the minimum length are left alone.
    short = vault.scrub("id=deadbeef1234")
    assert "deadbeef1234" in short.text


def test_short_hex_and_normal_identifiers_not_redacted() -> None:
    vault = make_vault()
    text = "insert_execution_transcript and commit 27366ed"
    result = vault.scrub(text)
    assert result.text == text


def test_repeated_secret_reuses_same_placeholder() -> None:
    vault = make_vault()
    result = vault.scrub(f"{GHP} and again {GHP}")
    assert result.text.count("[SEC_01]") == 2
    assert len(vault) == 1


def test_allowlisted_values_are_preserved(tmp_path: Path) -> None:
    vault = make_vault()
    digest = vault.internal_hash("harness-internal-payload")
    assert len(digest) == 64
    result = vault.scrub(f"integrity={digest}")
    assert digest in result.text
    assert not PLACEHOLDER_RE.search(result.text)

    # Explicit allowlist also works for lockfile-style digests.
    lock_hash = "sha256:" + "0123456789abcdef" * 4
    vault.allow_hash(lock_hash)
    result = vault.scrub(lock_hash)
    assert lock_hash in result.text
    assert not PLACEHOLDER_RE.search(result.text)


def test_lockfile_integrity_hashes_are_auto_allowlisted(tmp_path: Path) -> None:
    digest = "a1b2c3d4e5f60718293a4b5c6d7e8f90" * 2
    (tmp_path / "uv.lock").write_text(
        f'[[package]]\nname = "demo"\nversion = "1.0"\n'
        f'sdist = {{ url = "https://example.invalid/demo.tar.gz", '
        f'hash = "sha256:{digest}" }}\n',
        encoding="utf-8",
    )
    vault = LocalTokenVault(
        repo_root=tmp_path,
        include_repo_git_shas=False,
        include_lockfile_hashes=True,
    )
    result = vault.scrub(f"sha256:{digest}")
    assert digest in result.text
    assert not PLACEHOLDER_RE.search(result.text)


def _git_available() -> bool:
    try:
        completed = subprocess.run(
            ["git", "--version"],
            capture_output=True,
            text=True,
            check=False,
            timeout=10,
        )
    except (OSError, subprocess.SubprocessError):
        return False
    return completed.returncode == 0


@pytest.mark.skipif(not _git_available(), reason="git is not installed")
def test_repo_git_shas_are_auto_allowlisted(tmp_path: Path) -> None:
    def git(*args: str) -> str:
        completed = subprocess.run(
            [
                "git",
                "-C",
                str(tmp_path),
                "-c",
                "user.name=DeltaHarness Tests",
                "-c",
                "user.email=tests@example.invalid",
                *args,
            ],
            capture_output=True,
            text=True,
            check=True,
            timeout=30,
        )
        return completed.stdout.strip()

    git("init", "-q")
    git("commit", "--allow-empty", "-q", "-m", "init")
    head_sha = git("rev-parse", "HEAD")
    assert len(head_sha) == 40

    vault = LocalTokenVault(
        repo_root=tmp_path,
        include_repo_git_shas=True,
        include_lockfile_hashes=False,
    )
    result = vault.scrub(f"commit {head_sha}")
    assert head_sha in result.text
    assert not PLACEHOLDER_RE.search(result.text)

    # A high-entropy hex string that is not a repo commit is still scrubbed.
    other_hex = "0123456789abcdef" * 3
    other = vault.scrub(other_hex)
    assert other_hex not in other.text
    assert PLACEHOLDER_RE.search(other.text)


def test_write_back_restores_only_to_origin_file(tmp_path: Path) -> None:
    origin = tmp_path / "src" / "config.py"
    origin.parent.mkdir()
    origin.write_text("", encoding="utf-8")
    other = tmp_path / "src" / "other.py"
    other.write_text("", encoding="utf-8")

    vault = make_vault()
    scrubbed = vault.scrub(f"TOKEN = '{GHP}'", origin_path=origin)
    assert GHP not in scrubbed.text
    assert "[SEC_01]" in scrubbed.text

    restored = vault.restore_for_write(scrubbed, origin)
    assert restored == f"TOKEN = '{GHP}'"

    # Path spelling differences resolving to the same file are allowed.
    alias = origin.parent / ".." / "src" / "config.py"
    assert vault.restore_for_write(scrubbed, alias) == restored

    with pytest.raises(WriteBackViolation):
        vault.restore_for_write(scrubbed, other)

    with pytest.raises(WriteBackViolation):
        vault.restore_for_write(scrubbed, tmp_path / "config.py")


def test_unknown_placeholder_is_rejected_on_write_back(tmp_path: Path) -> None:
    vault = make_vault()
    with pytest.raises(WriteBackViolation):
        vault.restore_for_write("x = [SEC_99]", tmp_path / "any.py")


def test_single_digit_placeholder_is_guarded(tmp_path: Path) -> None:
    vault = make_vault()
    assert PLACEHOLDER_RE.search("[SEC_1]") is not None
    assert vault.contains_placeholders("[SEC_1]") is True
    with pytest.raises(WriteBackViolation):
        vault.restore_for_write("x = [SEC_1]", tmp_path / "any.py")
    with pytest.raises(WriteBackViolation):
        vault.restore_for_shell("echo [SEC_1]")
    with pytest.raises(WriteBackViolation):
        vault.restore_for_http('{"x": "[SEC_1]"}')


def test_restore_for_shell_and_http_never_de_tokenizes(tmp_path: Path) -> None:
    vault = make_vault()
    scrubbed = vault.scrub(f"curl -H 'Authorization: Bearer {GHP}'", origin_path=tmp_path / "a.sh")
    assert "[SEC_01]" in scrubbed.text
    with pytest.raises(WriteBackViolation):
        vault.restore_for_shell(scrubbed)
    with pytest.raises(WriteBackViolation):
        vault.restore_for_http(scrubbed)
    # Plain text without placeholders passes through.
    assert vault.restore_for_shell("echo hi") == "echo hi"
    assert vault.restore_for_http("{}") == "{}"


def test_scrub_message_keeps_tool_call_ids_and_scrubs_content_and_arguments() -> None:
    vault = make_vault()
    call_id = "call_" + "9f86d081884c7d659a2feaa0c55ad015"
    assert make_vault().scrub(call_id).text != call_id

    assistant = vault.scrub_message(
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
                            {"path": "audit.txt", "content": GHP}
                        ),
                    },
                }
            ],
        }
    )
    call = assistant["tool_calls"][0]
    assert call["id"] == call_id
    assert GHP not in assistant["content"]
    assert "[SEC_" in assistant["content"]
    assert GHP not in call["function"]["arguments"]
    assert "[SEC_" in call["function"]["arguments"]

    tool_message = vault.scrub_message(
        {
            "role": "tool",
            "tool_call_id": call_id,
            "name": "write_file",
            "content": f"wrote {GHP}",
        }
    )
    assert tool_message["tool_call_id"] == call_id
    assert GHP not in tool_message["content"]
    assert "[SEC_" in tool_message["content"]

    payload = vault.scrub_tool_calls_json([call])
    stored = json.loads(payload.text)
    assert stored[0]["id"] == call_id
    assert GHP not in stored[0]["function"]["arguments"]
    assert "[SEC_" in stored[0]["function"]["arguments"]


def test_scrub_returns_safe_placeholder_for_all_dummy_secrets() -> None:
    vault = make_vault()
    payload = json.dumps(
        {
            "ghp": GHP,
            "sk": SK,
            "akia": AKIA,
            "jwt": JWT,
            "note": "normal text",
        }
    )
    scrubbed = vault.scrub(payload)
    for secret in (GHP, SK, AKIA, JWT):
        assert secret not in scrubbed.text
    assert "normal text" in scrubbed.text
    assert "SEC_" in scrubbed.text


# --- Credential URLs --------------------------------------------------------


def test_credential_url_scrubs_only_password_and_restores_origin(
    tmp_path: Path,
) -> None:
    vault = make_vault()
    origin = tmp_path / "db.conf"
    origin.write_text("", encoding="utf-8")
    url = "postgres://admin:S3cretPass@db.local:5432/app"

    result = vault.scrub(f"DSN={url}", origin_path=origin)
    assert result.text == "DSN=postgres://admin:[SEC_01]@db.local:5432/app"
    assert "S3cretPass" not in result.text
    assert "admin" in result.text
    assert "db.local:5432/app" in result.text
    assert vault.restore_for_write(result, origin) == f"DSN={url}"

    other = tmp_path / "other.conf"
    other.write_text("", encoding="utf-8")
    with pytest.raises(WriteBackViolation):
        vault.restore_for_write(result, other)


def test_credential_url_password_never_reaches_http_or_sqlite(tmp_path: Path) -> None:
    import asyncio
    import json

    import httpx

    from delta_harness.ledger import db
    from delta_harness.router import NineRouterClient
    from delta_harness.tools.files import write_file
    from delta_harness.tools.path_guard import PathGuard
    from delta_harness.tools.receipts import create_receipt

    vault = make_vault()
    origin = tmp_path / "db.conf"
    origin.write_text("", encoding="utf-8")
    password = "S3cretPass"
    url = f"postgres://admin:{password}@db.local:5432/app"
    seen: list[bytes] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request.content)
        return httpx.Response(
            200,
            json={
                "id": "url-1",
                "model": "kenari/test-executor",
                "choices": [
                    {
                        "message": {"role": "assistant", "content": "ok"},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {"prompt_tokens": 3000, "completion_tokens": 5},
            },
        )

    usage_db = tmp_path / "global_usage.db"
    client = NineRouterClient(
        make_config_for_router(),
        usage_db_path=usage_db,
        vault=vault,
        transport=httpx.MockTransport(handler),
        retry_backoff_sec=0.0,
    )
    asyncio.run(
        client.chat(
            [{"role": "user", "content": f"DSN={url}"}],
            request_id="req-url",
        )
    )
    payload = seen[0].decode("utf-8")
    assert password not in payload
    assert PLACEHOLDER_RE.search(payload) is not None

    ledger_path = tmp_path / "ledger.db"
    db.init_ledger_db(ledger_path)
    conn = db.connect(ledger_path)
    try:
        db.insert_session(conn, session_id="S-url", pinned_prefix_hash="h")
        scrubbed = vault.scrub(f"DSN={url}", origin_path=origin)
        db.insert_execution_transcript(
            conn,
            session_id="S-url",
            epoch_number=1,
            turn_index=1,
            role="user",
            content_scrubbed=scrubbed,
        )
        create_receipt(
            conn,
            vault,
            session_id="S-url",
            tool_name="shell",
            command_or_target=f"psql {url}",
            raw_output=f"DSN={url}\nAssertionError: database down",
            exit_code=1,
        )
        conn.commit()
        tables = [
            row[0]
            for row in conn.execute(
                "SELECT name FROM sqlite_master WHERE type = 'table'"
            )
        ]
        dump = []
        for table in tables:
            for row in conn.execute(f'SELECT * FROM "{table}"'):
                dump.append(repr(tuple(row)))
        assert password not in "\n".join(dump)
    finally:
        conn.close()

    written = write_file(
        origin,
        scrubbed.text,
        guard=PathGuard(tmp_path),
        vault=vault,
        workspace=tmp_path,
    )
    assert "wrote" in written
    assert origin.read_text(encoding="utf-8") == f"DSN={url}"


def make_config_for_router() -> dict:
    from delta_harness.config import load_config

    config_path = Path(__file__).resolve().parent / "fixtures" / "harness.config.json"
    return load_config(config_path)


# --- Seeding above persisted [SEC_XX] placeholders --------------------------


def test_seed_next_id_advances_above_existing_placeholders() -> None:
    vault = make_vault()
    assert vault.seed_next_id(["[SEC_04] keep", "plain", "[SEC_07] too"]) == 8
    result = vault.scrub(f"value {GHP}")
    assert "[SEC_08]" in result.text
    # refresh_next_id is monotonic and never undoes SQLite seeding.
    vault.refresh_next_id()
    assert vault.next_id == 9


def test_seed_from_ledger_prevents_cross_session_collisions(tmp_path: Path) -> None:
    from delta_harness.ledger import db

    db_path = tmp_path / "ledger.db"
    db.init_ledger_db(db_path)
    conn = db.connect(db_path)
    try:
        db.insert_session(conn, session_id="S-1", pinned_prefix_hash="h1")
        conn.commit()
        first_vault = make_vault()
        first = first_vault.scrub(f"token {GHP}")
        assert "[SEC_01]" in first.text
        db.insert_execution_transcript(
            conn,
            session_id="S-1",
            epoch_number=1,
            turn_index=1,
            role="user",
            content_scrubbed=first,
        )
        conn.commit()

        # A fresh vault for another session on the same SQLite ledger must
        # not allocate [SEC_01] again.
        second_vault = make_vault()
        assert second_vault.seed_from_ledger(conn) == 2
        second = second_vault.scrub(f"token {GHP}")
        assert "[SEC_02]" in second.text
        assert "[SEC_01]" not in second.text

        db.insert_session(conn, session_id="S-2", pinned_prefix_hash="h2")
        conn.commit()
        assert db.max_secret_placeholder_id(conn, session_id="S-1") == 1
        assert db.max_secret_placeholder_id(conn, session_id="S-2") == 0
        assert db.max_secret_placeholder_id(conn) == 1

        # A truly fresh ledger/vault still starts at [SEC_01].
        fresh_vault = make_vault()
        assert "[SEC_01]" in fresh_vault.scrub(f"token {SK}").text
    finally:
        conn.close()


@pytest.mark.parametrize(
    "key",
    [
        "api key",
        "api\u00a0key",
        "api\u200b_key",
        "ｔｏｋｅｎ",
        "to\u0301ken",
        "t\u043eken",
        "tokens",
        "secrets",
        "passwords",
        "passwds",
        "passphrases",
        "api_keys",
        "access_keys",
        "secret_keys",
        "private_keys",
        "authorizations",
        "cookies",
    ],
)
def test_json_unicode_space_and_plural_sensitive_keys_are_redacted(
    key: str,
) -> None:
    vault = make_vault()
    secret = "abcdefgh12345678"
    payload = json.dumps({key: secret}, ensure_ascii=False)

    result = vault.scrub(payload)
    assert secret not in result.text
    parsed = json.loads(result.text)
    assert PLACEHOLDER_RE.fullmatch(parsed[key])


@pytest.mark.parametrize(
    "text",
    [
        "tokens=abcdefgh12345678",
        "secrets: abcdefgh12345678",
        "passwords=abcdefgh12345678",
        "api_keys=abcdefgh12345678",
        "access_tokens=abcdefgh12345678",
        "refresh_tokens=abcdefgh12345678",
        "authorizations: Bearer abcdefgh12345678",
        "tokens 'abcdefghijklmnop1234'",
    ],
)
def test_keyword_plural_forms_are_redacted(text: str) -> None:
    vault = make_vault()
    result = vault.scrub(text)
    assert "abcdefgh12345678" not in result.text
    assert "abcdefghijklmnop1234" not in result.text
    assert PLACEHOLDER_RE.search(result.text)


def test_vault_does_not_redact_python_lambda_and_attribute_refs() -> None:
    vault = make_vault()
    samples = [
        "key=lambda k: k",
        "f(lambda x: x)",
        "lambda: 1",
        "def f():\n    return lambda x: x",
        "d = {'k': lambda x: x}",
        "x = lambda",
        "secret = lambda value: value",
    ]
    for text in samples:
        result = vault.scrub(text)
        assert result.text == text
        assert "lambda" in result.text
        assert PLACEHOLDER_RE.search(result.text) is None

    # Real high-entropy literals and explicitly registered secrets stay redacted.
    literal = make_vault().scrub(f"value={GHP}")
    assert GHP not in literal.text
    assert PLACEHOLDER_RE.search(literal.text)

    registered_value = "z9Y8x7W6v5U4t3S2r1Q0p9O8n7M6"
    vault.register_secret(registered_value)
    registered = vault.scrub(f"note {registered_value}")
    assert registered_value not in registered.text
    assert PLACEHOLDER_RE.search(registered.text)


def test_vault_attribute_reference_not_redacted() -> None:
    vault = make_vault()
    samples = [
        "secret = obj.attr",
        "secret = plan.api_key",
        "y = obj.attr",
        "secret = module.submodule.attribute",
        "secret = foo_long_name123(bar)",
        "secret = my_variable",
    ]
    for text in samples:
        result = vault.scrub(text)
        assert result.text == text
        assert PLACEHOLDER_RE.search(result.text) is None

    # A literal secret on the right side is still redacted.
    literal = make_vault().scrub(f'X = "{SK}"')
    assert SK not in literal.text
    assert PLACEHOLDER_RE.search(literal.text)


def test_custom_toml_patterns_redact_and_preserve_origin_writeback(tmp_path: Path) -> None:
    patterns = tmp_path / "vault_patterns.toml"
    patterns.write_text(
        '[[patterns]]\nname = "internal-ticket"\nregex = "TKT-[A-Z]{2}-[0-9]{4}"\n',
        encoding="utf-8",
    )
    vault = make_vault(custom_patterns_file=patterns)
    assert vault.custom_pattern_count == 1
    origin = tmp_path / "ticket.txt"
    origin.write_text("", encoding="utf-8")
    other = tmp_path / "other.txt"
    other.write_text("", encoding="utf-8")
    scrubbed = vault.scrub("ticket TKT-AB-1234", origin_path=origin)
    assert "TKT-AB-1234" not in scrubbed.text
    assert "[SEC_01]" in scrubbed.text
    assert vault.restore_for_write(scrubbed, origin) == "ticket TKT-AB-1234"
    with pytest.raises(WriteBackViolation):
        vault.restore_for_write(scrubbed, other)
    with pytest.raises(WriteBackViolation):
        vault.restore_for_shell(scrubbed)


def test_custom_patterns_missing_invalid_and_empty_are_ignored(tmp_path: Path) -> None:
    missing = make_vault(custom_patterns_file=tmp_path / "missing.toml")
    assert missing.custom_pattern_count == 0

    invalid = tmp_path / "invalid.toml"
    invalid.write_text("this is = [not toml", encoding="utf-8")
    assert make_vault(custom_patterns_file=invalid).custom_pattern_count == 0

    bad_regex = tmp_path / "bad_regex.toml"
    bad_regex.write_text(
        '[[patterns]]\nname = "bad"\nregex = "("\n', encoding="utf-8"
    )
    vault = make_vault(custom_patterns_file=bad_regex)
    assert vault.custom_pattern_count == 0
    assert vault.scrub("normal text").text == "normal text"

    zero_width = tmp_path / "zero.toml"
    zero_width.write_text(
        '[[patterns]]\nname = "empty"\nregex = "x*"\n', encoding="utf-8"
    )
    zero_vault = make_vault(custom_patterns_file=zero_width)
    assert zero_vault.scrub("plain").text == "plain"


def test_custom_toml_flags_and_inline_patterns(tmp_path: Path) -> None:
    patterns = tmp_path / "flags.toml"
    patterns.write_text(
        '[patterns]\n'
        'token_like = { regex = "cust_[0-9a-f]{8}", flags = "i" }\n',
        encoding="utf-8",
    )
    vault = make_vault(custom_patterns_file=patterns)
    result = vault.scrub("CUST_ABCDEF12")
    assert "CUST_ABCDEF12" not in result.text
    assert PLACEHOLDER_RE.search(result.text)

    inline = make_vault(custom_patterns=["XYZ-[0-9]{3}"])
    assert "XYZ-777" not in inline.scrub("code XYZ-777").text
