"""Tests for the Windows-aware path guard (FR-12)."""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

import pytest

from delta_harness.tools.path_guard import (
    PathConfirmationRequired,
    PathDenied,
    PathGuard,
    canonicalize,
    open_verified,
)


@pytest.fixture
def workspace(tmp_path: Path) -> Path:
    root = tmp_path / "workspace"
    (root / "src").mkdir(parents=True)
    (root / "src" / "app.py").write_bytes(b"print('ok')\n")
    return root


@pytest.fixture
def guard(workspace: Path) -> PathGuard:
    return PathGuard(workspace)


@pytest.mark.parametrize(
    "relative",
    [
        ".env",
        ".env.local",
        "src/.env",
        "src/.env.production",
        "server.pem",
        "certs/key.key",
        ".ssh/id_rsa",
        "sub/.aws/credentials",
        "credentials/service.json",
        "deep/nested/credentials/token.txt",
        ".npmrc",
        ".git-credentials",
        ".netrc",
        "backup.pfx",
        "infra/terraform.tfstate",
        "infra/prod.tfstate.backup",
    ],
)
def test_denied_paths_are_blocked_for_read_and_write(
    guard: PathGuard, workspace: Path, relative: str
) -> None:
    for candidate in (relative, workspace / relative):
        read = guard.check_read(candidate)
        write = guard.check_write(candidate)
        assert read.denied, (candidate, read)
        assert write.denied, (candidate, write)

        with pytest.raises(PathDenied):
            guard.require(candidate, operation="read")
        with pytest.raises(PathDenied):
            guard.require(candidate, operation="write", confirmed=True)


def test_deny_matching_is_case_insensitive(guard: PathGuard, workspace: Path) -> None:
    assert guard.check_read(".ENV").denied
    assert guard.check_read("src/.Env.Local").denied
    assert guard.check_read(str(workspace / "Certs" / "KEY.PEM")).denied


def test_normal_workspace_file_is_allowed(guard: PathGuard, workspace: Path) -> None:
    target = workspace / "src" / "app.py"
    assert guard.check_read(target).allowed
    assert guard.check_write(target).allowed
    assert guard.require(target, operation="write").allowed


@pytest.mark.parametrize(
    "raw,reason",
    [
        ("", "invalid_path:empty"),
        ("   ", "invalid_path:empty"),
        ("src/app.py\x00.txt", "invalid_path:nul_byte"),
        (".env::$DATA", "invalid_path:ads_colon"),
        ("src/app.py:secret", "invalid_path:ads_colon"),
        (".env.", "invalid_path:trailing_dot_or_space"),
        (".env ", "invalid_path:trailing_dot_or_space"),
        ("src/credentials./x.txt", "invalid_path:trailing_dot_or_space"),
        ("PROGRA~1/app.py", "invalid_path:short_name_8_3"),
        ("src/APP~1.py", "invalid_path:short_name_8_3"),
        ("\\\\?\\C:\\project\\DeltaHarness\\.env", "invalid_path:extended_path_prefix"),
    ],
)
def test_windows_path_bypass_syntax_is_rejected(
    guard: PathGuard, raw: str, reason: str
) -> None:
    result = guard.check(raw, operation="read")
    assert result.denied
    assert result.reason == reason
    with pytest.raises(PathDenied):
        guard.require(raw, operation="read")


@pytest.mark.skipif(os.name != "nt", reason="Windows-only device path")
@pytest.mark.parametrize(
    "raw,reason",
    [
        ("\\\\.\\NUL", "invalid_path:device_path_prefix"),
    ],
)
def test_windows_device_path_is_rejected(
    guard: PathGuard, raw: str, reason: str
) -> None:
    """``\\\\.\\NUL`` is rejected on Windows; not applicable to non-Windows."""
    result = guard.check(raw, operation="read")
    assert result.denied
    assert result.reason == reason
    with pytest.raises(PathDenied):
        guard.require(raw, operation="read")


def test_harness_config_and_state_dir_are_never_writable(
    guard: PathGuard, workspace: Path
) -> None:
    config_file = workspace / "harness.config.json"
    config_file.write_text("{}", encoding="utf-8")
    state_db = workspace / ".delta_harness" / "ledger.db"
    state_db.parent.mkdir()

    # Reading is permitted, writing always requires no confirmation path: deny.
    assert guard.check_read(config_file).allowed
    assert guard.check_write(config_file).denied
    assert guard.check_write(config_file).reason == "never_write"
    with pytest.raises(PathDenied):
        guard.require(config_file, operation="write", confirmed=True)

    assert guard.check_write(state_db).denied
    assert guard.check_write(workspace / ".delta_harness").denied
    assert guard.check_write(workspace / ".delta_harness" / "nested" / "x").denied
    with pytest.raises(PathDenied):
        guard.require(state_db, operation="write", confirmed=True)

    nested_config = workspace / "sub" / "harness.config.json"
    assert guard.check_write(nested_config).denied


@pytest.mark.parametrize(
    "relative",
    [
        "AGENTS.md",
        "SECURITY.md",
        "AGENT_LEARNINGS.md",
        "AGENTS_CHECKPOINT.md",
        ".git/config",
        ".github/workflows/ci.yml",
        ".gitlab-ci.yml",
        "package.json",
        "pyproject.toml",
    ],
)
def test_protected_files_need_confirmation_for_write(
    guard: PathGuard, workspace: Path, relative: str
) -> None:
    target = workspace / relative
    # Reads are allowed without confirmation.
    assert guard.check_read(target).allowed
    result = guard.check_write(target)
    assert result.requires_confirmation
    assert result.reason == "protected_path"

    with pytest.raises(PathConfirmationRequired):
        guard.require(target, operation="write")
    assert guard.require(target, operation="write", confirmed=True).requires_confirmation


def test_deny_takes_precedence_over_protected(guard: PathGuard, workspace: Path) -> None:
    # A .env inside .git is still denied, not merely confirmation-gated.
    result = guard.check_write(workspace / ".git" / ".env")
    assert result.denied


def test_symlink_or_junction_targeting_denied_path_is_blocked(
    guard: PathGuard, workspace: Path, tmp_path: Path
) -> None:
    secret = tmp_path / "outside" / ".env"
    secret.parent.mkdir()
    secret.write_text("DUMMY=1\n", encoding="utf-8")

    link = workspace / "innocent.txt"
    created = False
    try:
        os.symlink(secret, link)
        created = True
    except (OSError, NotImplementedError):
        if os.name == "nt":
            completed = subprocess.run(
                ["cmd", "/c", "mklink", "/J", str(link), str(secret.parent)],
                capture_output=True,
                text=True,
                check=False,
            )
            if completed.returncode == 0:
                created = True
                # Junction points at the directory; the file inside is denied.
                link = link / ".env"
    if not created:
        pytest.skip("cannot create symlink or junction on this system")

    try:
        assert guard.check_read(link).denied
        with pytest.raises(PathDenied):
            guard.require(link, operation="read")
    finally:
        try:
            if link.is_dir() and not link.is_symlink():
                os.rmdir(link)
            else:
                link.unlink()
        except OSError:
            pass


def test_canonicalize_resolves_relative_and_case(workspace: Path) -> None:
    first = canonicalize(workspace / "src" / "app.py")
    second = canonicalize(workspace / "src" / ".." / "src" / "app.py")
    assert first == second
    assert first == os.path.normcase(first)


def test_from_config_uses_deny_paths_from_file(tmp_path: Path) -> None:
    config = tmp_path / "harness.config.json"
    config.write_text(
        '{"guard": {"deny_paths": ["**/*.secret", "**/private/**"]}}',
        encoding="utf-8",
    )
    guard = PathGuard.from_config(config, root=tmp_path)
    assert guard.check_read(tmp_path / "data.secret").denied
    assert guard.check_read(tmp_path / "private" / "file.txt").denied
    assert guard.check_read(tmp_path / "normal.txt").allowed


def test_open_verified_reads_allowed_and_blocks_denied(
    guard: PathGuard, workspace: Path
) -> None:
    target = workspace / "src" / "app.py"
    with open_verified(target, "r", guard=guard) as handle:
        assert handle.read() == "print('ok')\n"

    env_file = workspace / ".env"
    env_file.write_text("DUMMY=1\n", encoding="utf-8")
    with pytest.raises(PathDenied):
        with open_verified(env_file, "r", guard=guard):
            pass
    with pytest.raises(PathDenied):
        with open_verified(workspace / ".env.new", "w", guard=guard) as handle:
            handle.write("x")
    assert not (workspace / ".env.new").exists()


def test_open_verified_write_roundtrip_and_protected_confirmation(
    guard: PathGuard, workspace: Path
) -> None:
    target = workspace / "src" / "new_module.py"
    with open_verified(target, "w", guard=guard) as handle:
        handle.write("value = 1\n")
    assert target.read_text(encoding="utf-8") == "value = 1\n"

    readme = workspace / "AGENTS.md"
    with pytest.raises(PathConfirmationRequired):
        with open_verified(readme, "w", guard=guard) as handle:
            handle.write("x")

    with open_verified(readme, "w", guard=guard, confirmed=True) as handle:
        handle.write("x")
    assert readme.read_text(encoding="utf-8") == "x"


def test_require_rejects_unknown_operation(guard: PathGuard) -> None:
    with pytest.raises(ValueError):
        guard.check("file.txt", operation="delete")


def test_path_like_objects_are_accepted(guard: PathGuard, workspace: Path) -> None:
    assert guard.check_read(workspace / "src" / "app.py").allowed
    assert guard.check_read(Path(".env")).denied
