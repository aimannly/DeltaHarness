"""Tests for the Local Token Vault and write-back de-tokenization guard."""

from __future__ import annotations

import json
import subprocess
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
