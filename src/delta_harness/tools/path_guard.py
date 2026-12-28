"""Windows-aware path guard for file read/write tools (FR-12).

Every file access must pass through :class:`PathGuard` before opening.  The
guard canonicalises paths (``realpath`` + ``normcase``), rejects Windows path
bypass syntax (ADS, trailing dot/space, 8.3 short names, ``\\\\?\\`` prefixes),
blocks deny-listed paths, and marks protected files as requiring confirmation.
"""

from __future__ import annotations

import os
import re
import sys
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import IO, Any
from urllib.parse import unquote

from delta_harness.auth import api_key_ref_kind
from delta_harness.config import find_config, load_raw_config

__all__ = [
    "PathCheckResult",
    "PathConfirmationRequired",
    "PathDenied",
    "PathGuard",
    "PathGuardError",
    "canonicalize",
    "open_verified",
]

DEFAULT_DENY_PATTERNS: tuple[str, ...] = (
    "**/.env*",
    "**/*.pem",
    "**/*.key",
    "**/credentials/**",
    "**/.ssh/**",
    "**/.aws/**",
    "**/.npmrc",
    "**/.git-credentials",
    "**/.netrc",
    "**/*.pfx",
    "**/*.tfstate*",
)

NEVER_WRITE_PATTERNS: tuple[str, ...] = (
    "harness.config.json",
    "**/harness.config.json",
    "harness.config.jsonc",
    "**/harness.config.jsonc",
    ".delta_harness",
    ".delta_harness/**",
    "**/.delta_harness",
    "**/.delta_harness/**",
    "auth.json",
    "**/auth.json",
)

PROTECTED_PATTERNS: tuple[str, ...] = (
    "AGENTS.md",
    "**/AGENTS.md",
    "SECURITY.md",
    "**/SECURITY.md",
    "AGENT_LEARNINGS.md",
    "**/AGENT_LEARNINGS.md",
    "AGENTS_CHECKPOINT.md",
    "**/AGENTS_CHECKPOINT.md",
    ".git",
    ".git/**",
    "**/.git",
    "**/.git/**",
    ".github/**",
    "**/.github/**",
    ".gitlab-ci.yml",
    "**/.gitlab-ci.yml",
    ".travis.yml",
    "**/.travis.yml",
    ".circleci/**",
    "**/.circleci/**",
    "azure-pipelines.yml",
    "**/azure-pipelines.yml",
    "appveyor.yml",
    "**/appveyor.yml",
    "Jenkinsfile",
    "**/Jenkinsfile",
    "package.json",
    "**/package.json",
    "pyproject.toml",
    "**/pyproject.toml",
)

_SHORT_NAME_RE = re.compile(r"~\d+(?:\.|$)")


def _strip_extended_prefix(path: str) -> str:
    if path.startswith("\\\\?\\"):
        rest = path[4:]
        if rest.upper().startswith("UNC\\"):
            return "\\\\" + rest[4:]
        return rest
    return path


def canonicalize(path: str | os.PathLike[str]) -> str:
    """Return ``realpath`` + ``normcase`` for security comparisons."""
    raw = os.fspath(path)
    resolved = os.path.realpath(os.path.abspath(raw))
    return os.path.normcase(_strip_extended_prefix(resolved))


def _validate_raw_path(raw: str) -> str | None:
    if not raw.strip():
        return "empty"
    if "\x00" in raw:
        return "nul_byte"

    lowered_sep = raw.replace("/", "\\")
    if lowered_sep.startswith("\\\\?\\"):
        return "extended_path_prefix"
    if lowered_sep.startswith("\\\\.\\"):
        return "device_path_prefix"

    # Alternate data streams: any colon beyond the drive letter colon.
    start = 2 if len(raw) >= 2 and raw[0].isalpha() and raw[1] == ":" else 0
    if ":" in raw[start:]:
        return "ads_colon"

    for part in re.split(r"[\\/]+", raw):
        if not part or part in {".", ".."}:
            continue
        if part.endswith(".") or part.endswith(" "):
            return "trailing_dot_or_space"
        if _SHORT_NAME_RE.search(part):
            return "short_name_8_3"

    if os.name == "nt" and _has_windows_short_alias(raw):
        return "short_name_8_3"
    return None


def _has_windows_short_alias(raw: str) -> bool:
    if not os.path.exists(raw):
        return False
    try:
        import ctypes

        absolute = os.path.abspath(raw)
        buffer = ctypes.create_unicode_buffer(32768)
        length = ctypes.windll.kernel32.GetLongPathNameW(
            absolute, buffer, len(buffer)
        )
        if not length or length >= len(buffer):
            return False
        long_path = buffer.value
        return os.path.normcase(os.path.abspath(long_path)) != os.path.normcase(
            absolute
        )
    except Exception:
        return False


@lru_cache(maxsize=256)
def _glob_regex(pattern: str) -> re.Pattern[str]:
    pat = pattern.replace("\\", "/")
    if pat.startswith("./"):
        pat = pat[2:]
    out: list[str] = ["^"]
    i = 0
    while i < len(pat):
        char = pat[i]
        if char == "*":
            if i + 1 < len(pat) and pat[i + 1] == "*":
                if i + 2 < len(pat) and pat[i + 2] == "/":
                    out.append("(?:.*/)?")
                    i += 3
                else:
                    out.append(".*")
                    i += 2
            else:
                out.append("[^/]*")
                i += 1
        elif char == "?":
            out.append("[^/]")
            i += 1
        else:
            out.append(re.escape(char))
            i += 1
    out.append("$")
    return re.compile("".join(out), re.IGNORECASE)


def _is_within_root(canonical: str, root_canonical: str) -> bool:
    """Return True only when *canonical* is the root or beneath it."""
    try:
        common = os.path.commonpath((canonical, root_canonical))
    except ValueError:
        # Different drives / path flavours can never share a workspace root.
        return False
    return common == root_canonical


def _match_paths(canonical: str, root_canonical: str) -> tuple[str, ...]:
    abs_posix = canonical.replace("\\", "/")
    paths = [abs_posix]
    try:
        rel = os.path.relpath(canonical, root_canonical)
    except ValueError:
        rel = None
    if rel is not None and rel != os.curdir and not rel.startswith(os.pardir + os.sep):
        if rel != os.pardir:
            paths.append(rel.replace("\\", "/"))
    if "/" in abs_posix:
        paths.append(abs_posix.rsplit("/", 1)[-1])
    return tuple(dict.fromkeys(paths))


def _match_patterns(
    patterns: Sequence[str], canonical: str, root_canonical: str
) -> str | None:
    paths = _match_paths(canonical, root_canonical)
    for pattern in patterns:
        regex = _glob_regex(str(pattern))
        if any(regex.match(candidate) for candidate in paths):
            return str(pattern)
    return None


def _config_file_has_literal_key(canonical: str) -> bool:
    try:
        data = load_raw_config(canonical)
    except Exception:
        return False
    containers: list[Mapping[str, Any]] = []
    if isinstance(data, Mapping):
        containers.append(data)
        providers = data.get("providers")
        if isinstance(providers, Mapping):
            for entry in providers.values():
                if isinstance(entry, Mapping):
                    containers.append(entry)
        gateway = data.get("gateway")
        if isinstance(gateway, Mapping):
            containers.append(gateway)
    for container in containers:
        ref = container.get("api_key")
        if ref is not None and api_key_ref_kind(ref) == "literal":
            return True
    return False


@dataclass(frozen=True)
class PathCheckResult:
    canonical_path: str
    operation: str
    decision: str  # "allow" | "confirm" | "deny"
    reason: str | None = None
    matched_pattern: str | None = None

    @property
    def allowed(self) -> bool:
        return self.decision == "allow"

    @property
    def denied(self) -> bool:
        return self.decision == "deny"

    @property
    def requires_confirmation(self) -> bool:
        return self.decision == "confirm"


class PathGuardError(PermissionError):
    def __init__(self, message: str, result: PathCheckResult) -> None:
        super().__init__(message)
        self.result = result


class PathDenied(PathGuardError):
    """Path is forbidden (deny-list, invalid syntax, or never-writable)."""


class PathConfirmationRequired(PathGuardError):
    """Path is protected and needs explicit user confirmation."""


class PathGuard:
    def __init__(
        self,
        root: str | os.PathLike[str] | None = None,
        *,
        deny_paths: Sequence[str] | None = None,
        config: Mapping[str, Any] | None = None,
        protected_patterns: Sequence[str] | None = None,
    ) -> None:
        if deny_paths is None and config is not None:
            guard_cfg = config.get("guard", {})
            if isinstance(guard_cfg, Mapping):
                configured = guard_cfg.get("deny_paths")
                if configured is not None:
                    deny_paths = configured
        self._deny_patterns = tuple(
            deny_paths if deny_paths is not None else DEFAULT_DENY_PATTERNS
        )
        self._protected_patterns = tuple(
            protected_patterns
            if protected_patterns is not None
            else PROTECTED_PATTERNS
        )
        self._root_canonical = canonicalize(root if root is not None else Path.cwd())

    @classmethod
    def from_config(
        cls,
        config_path: str | os.PathLike[str] | None = None,
        *,
        root: str | os.PathLike[str] | None = None,
    ) -> "PathGuard":
        path = Path(config_path) if config_path is not None else find_config()
        if path is None:
            raise FileNotFoundError("harness.config.json not found")
        config = load_raw_config(path)
        workspace = root if root is not None else path.parent
        return cls(workspace, config=config)

    def __repr__(self) -> str:
        return f"PathGuard(root={self._root_canonical!r})"

    def check(
        self, path: str | os.PathLike[str], *, operation: str = "read"
    ) -> PathCheckResult:
        op = operation.lower()
        if op not in {"read", "write"}:
            raise ValueError(f"unsupported operation: {operation!r}")
        raw = os.fspath(path)
        if not isinstance(raw, str):
            raise TypeError("path must be str or os.PathLike[str]")
        invalid = _validate_raw_path(raw)
        if invalid is not None:
            return PathCheckResult(
                canonical_path="",
                operation=op,
                decision="deny",
                reason=f"invalid_path:{invalid}",
            )
        canonical = canonicalize(raw)
        return self._check_canonical(canonical, op)

    def _check_canonical(self, canonical: str, operation: str) -> PathCheckResult:
        if not _is_within_root(canonical, self._root_canonical):
            return PathCheckResult(
                canonical_path=canonical,
                operation=operation,
                decision="deny",
                reason="outside_workspace",
            )

        # Agent tools must never read auth.json or a config containing a
        # literal API key. Config files with only env/auth references remain
        # readable (legacy tests expect read access to harness.config.json).
        basename = os.path.basename(canonical).lower()
        if operation == "read":
            if basename == "auth.json":
                return PathCheckResult(
                    canonical_path=canonical,
                    operation=operation,
                    decision="deny",
                    reason="auth_store",
                )
            if basename in {"harness.config.json", "harness.config.jsonc"}:
                if _config_file_has_literal_key(canonical):
                    return PathCheckResult(
                        canonical_path=canonical,
                        operation=operation,
                        decision="deny",
                        reason="config_contains_key",
                    )

        matched = _match_patterns(
            self._deny_patterns, canonical, self._root_canonical
        )
        if matched is not None:
            return PathCheckResult(
                canonical_path=canonical,
                operation=operation,
                decision="deny",
                reason="deny_path",
                matched_pattern=matched,
            )

        if operation == "write":
            matched = _match_patterns(
                NEVER_WRITE_PATTERNS, canonical, self._root_canonical
            )
            if matched is not None:
                return PathCheckResult(
                    canonical_path=canonical,
                    operation=operation,
                    decision="deny",
                    reason="never_write",
                    matched_pattern=matched,
                )
            matched = _match_patterns(
                self._protected_patterns, canonical, self._root_canonical
            )
            if matched is not None:
                return PathCheckResult(
                    canonical_path=canonical,
                    operation=operation,
                    decision="confirm",
                    reason="protected_path",
                    matched_pattern=matched,
                )

        return PathCheckResult(
            canonical_path=canonical, operation=operation, decision="allow"
        )

    def check_read(self, path: str | os.PathLike[str]) -> PathCheckResult:
        return self.check(path, operation="read")

    def check_write(self, path: str | os.PathLike[str]) -> PathCheckResult:
        return self.check(path, operation="write")

    def require(
        self,
        path: str | os.PathLike[str],
        *,
        operation: str = "read",
        confirmed: bool = False,
    ) -> PathCheckResult:
        result = self.check(path, operation=operation)
        if result.denied:
            raise PathDenied(
                f"access denied ({result.reason}"
                + (f": {result.matched_pattern}" if result.matched_pattern else "")
                + f"): {path}",
                result,
            )
        if result.requires_confirmation and not confirmed:
            raise PathConfirmationRequired(
                f"confirmation required for protected path "
                f"({result.matched_pattern}): {path}",
                result,
            )
        return result


def _fd_canonical(fd: int) -> str | None:
    if os.name == "nt":
        try:
            import ctypes
            import msvcrt
            from ctypes import wintypes

            kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
            func = kernel32.GetFinalPathNameByHandleW
            func.argtypes = [
                wintypes.HANDLE,
                wintypes.LPWSTR,
                wintypes.DWORD,
                wintypes.DWORD,
            ]
            func.restype = wintypes.DWORD
            handle = msvcrt.get_osfhandle(fd)
            buffer = ctypes.create_unicode_buffer(32768)
            length = func(handle, buffer, len(buffer), 0)
            if length and length < len(buffer):
                return os.path.normcase(_strip_extended_prefix(buffer.value))
        except Exception:
            return None
        return None
    try:
        link = os.readlink(f"/proc/self/fd/{fd}")
    except OSError:
        return None
    return os.path.normcase(os.path.realpath(link))


@contextmanager
def open_verified(
    path: str | os.PathLike[str],
    mode: str = "r",
    *,
    guard: PathGuard,
    operation: str | None = None,
    confirmed: bool = False,
) -> Iterator[IO[Any]]:
    """Open a file after path validation and re-verify the opened handle.

    Re-checking the handle closes the symlink/junction replacement (TOCTOU)
    window as far as the OS exposes the final path of an open handle.
    """
    if operation is None:
        operation = "write" if any(ch in mode for ch in "wax+") else "read"
    result = guard.require(path, operation=operation, confirmed=confirmed)

    flags = 0
    if "+" in mode:
        flags |= os.O_RDWR
    elif any(ch in mode for ch in "wax"):
        flags |= os.O_WRONLY
    else:
        flags |= os.O_RDONLY
    if "w" in mode:
        # Truncation is deferred until after the opened handle is verified so
        # a symlink/junction swap cannot destroy an outside file.
        flags |= os.O_CREAT
    if "a" in mode:
        flags |= os.O_CREAT | os.O_APPEND
    if "x" in mode:
        flags |= os.O_CREAT | os.O_EXCL
    if "b" in mode and hasattr(os, "O_BINARY"):
        flags |= os.O_BINARY

    raw = os.fspath(path)
    fd = os.open(raw, flags, 0o666)
    try:
        actual = _fd_canonical(fd)
        if actual is None:
            raise PathDenied(
                f"handle re-check could not verify the opened path: {path}",
                PathCheckResult(
                    canonical_path="",
                    operation=operation,
                    decision="deny",
                    reason="unverified_handle",
                ),
            )
        handle_result = guard._check_canonical(actual, operation)
        if handle_result.denied:
            raise PathDenied(
                f"handle re-check denied ({handle_result.reason}): {path}",
                handle_result,
            )
        if handle_result.requires_confirmation and not confirmed:
            raise PathConfirmationRequired(
                "handle re-check requires confirmation for protected path: "
                f"{path}",
                handle_result,
            )
        if "w" in mode:
            os.ftruncate(fd, 0)
            os.lseek(fd, 0, os.SEEK_SET)
        if "b" in mode:
            stream = os.fdopen(fd, mode)
        else:
            stream = os.fdopen(fd, mode, encoding="utf-8", newline="")
    except BaseException:
        try:
            os.close(fd)
        except OSError:
            pass
        raise
    try:
        yield stream
    finally:
        stream.close()
