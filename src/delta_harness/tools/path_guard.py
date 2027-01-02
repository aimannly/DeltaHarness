"""Windows-aware path guard for file read/write tools (FR-12).

Every file access must pass through :class:`PathGuard` before opening.  The
guard canonicalises paths (``realpath`` + ``normcase``), rejects Windows path
bypass syntax (ADS, trailing dot/space, 8.3 short names, ``\\\\?\\`` prefixes),
blocks deny-listed paths, and marks protected files as requiring confirmation.
"""

from __future__ import annotations

import os
import re
import stat
import sys
import unicodedata
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import IO, Any
from urllib.parse import unquote

from delta_harness.config import find_config, load_raw_config
from delta_harness.tools.base import ToolDenied

__all__ = [
    "PathCheckResult",
    "PathConfirmationRequired",
    "PathDenied",
    "PathGuard",
    "PathGuardError",
    "canonicalize",
    "open_verified",
    "validate_raw_path",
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

# Built-in secret/config names that are always denied for read/write/delete,
# even when the project supplies a custom ``guard.deny_paths`` list.  These
# cover the sensitive file classes reported in the v0.5 security matrix.
BUILTIN_DENY_PATTERNS: tuple[str, ...] = (
    "**/env",
    "**/env.*",
    "**/*.env",
    "**/local.env",
    "**/environment.json",
    "**/environment.*",
    "**/id_rsa",
    "**/id_rsa.*",
    "**/id_rsa_*",
    "**/idrsa",
    "**/idrsa.*",
    "**/id_ed25519",
    "**/id_ed25519.*",
    "**/id_ed25519_*",
    "**/id_ecdsa",
    "**/id_ecdsa.*",
    "**/id_dsa",
    "**/id_dsa.*",
    "**/authorized_keys",
    "**/authorized_keys*",
    "**/.pgpass",
    "**/.pgpass.*",
    "**/*.pem",
    "**/*.key",
    "**/*.p12",
    "**/*.jks",
    "**/*.ppk",
    "**/*.kdbx",
    "**/*.keystore",
    "**/kubeconfig",
    "**/.kube/config",
    "**/.docker/config.json",
    "**/docker/config.json",
    "**/credentials.json",
    "**/credentials.jsonc",
    "**/credentials.json.*",
    "**/secrets.json",
    "**/secrets.jsonc",
    "**/secrets.py",
    "**/secrets.*",
    "**/tokens.txt",
    "**/tokens.json",
)

# Sensitive config-like names: reading requires confirmation unless the file
# contains a literal credential (then it is denied), writing requires
# confirmation, and deleting still asks for confirmation.
SENSITIVE_CONFIG_NAMES: frozenset[str] = frozenset(
    {
        "config.json",
        "config.jsonc",
        "settings.json",
        "settings.jsonc",
        "appsettings.json",
        "appsettings.jsonc",
        "opencode.json",
        "opencode.jsonc",
    }
)

_BACKUP_SUFFIX_RE = re.compile(
    r"(?:(?:\.(?:bak|backup|old|orig|save|tmp|copy|swp|swo))|"
    r"(?:[-_.]?(?:bak|backup|old|orig))|~)+$",
    re.IGNORECASE,
)
_SENSITIVE_SECRET_EXTENSIONS = (
    ".pem",
    ".key",
    ".p12",
    ".pfx",
    ".jks",
    ".ppk",
    ".kdbx",
    ".keystore",
)


def _strip_backup_suffix(name: str) -> str:
    base = name
    for _ in range(4):
        updated = _BACKUP_SUFFIX_RE.sub("", base)
        if updated == base or not updated:
            break
        base = updated
    return base


def sensitive_name_kind(
    basename: str, *, path_parts: Sequence[str] | None = None
) -> str | None:
    """Classify a basename (and optional directory parts) as secret/config.

    ``"secret"`` means deny for read/write/delete; ``"config"`` means
    confirmation-gated (with literal-key content checks).  Backup suffixes
    (``.bak``, ``_backup``, ``~``), case variants and near-miss names such as
    ``idrsa.bak`` / ``secrets.py`` / ``appsettings.Development.json`` are
    normalized before matching.
    """
    normalized = normalize_for_guard(str(basename or "")).casefold()
    if not normalized:
        return None
    base = _strip_backup_suffix(normalized)
    lower_parts = [
        normalize_for_guard(str(part)).casefold()
        for part in (path_parts or ())
        if str(part or "")
    ]
    # Directory-scoped credential files (including prefix variants).
    if lower_parts:
        parts_without_file = lower_parts[:-1] if lower_parts[-1] == normalized else lower_parts
        if (
            ".kube" in parts_without_file
            or any(re.search(r"(?:^|[._-])kube$", part) for part in parts_without_file)
        ) and base == "config":
            return "secret"
        if ".docker" in parts_without_file and base in {
            "config.json",
            "config.jsonc",
        }:
            return "secret"
        if lower_parts[-2:] == ["docker", "config.json"]:
            return "secret"

    if base in {
        "env",
        "local.env",
        "environment.json",
        "auth.json",
        "auth.jsonc",
        "authorized_keys",
        "authorized_keys2",
        ".pgpass",
        ".pgpass.conf",
        "kubeconfig",
        ".dockercfg",
        ".npmrc",
        ".netrc",
        ".git-credentials",
        ".gitconfig",
        ".my.cnf",
    }:
        return "secret"
    if (
        base.startswith(".env")
        or base.startswith("env.")
        or base.startswith("environment.")
        or base.endswith(".env")
    ):
        return "secret"
    if base.endswith(_SENSITIVE_SECRET_EXTENSIONS):
        return "secret"
    if re.match(r"^id[_-]?(?:rsa|ed25519|ecdsa|dsa|key|id)", base):
        return "secret"
    # Prefix/suffix near-misses such as ``my_id_rsa``, ``db_secrets.py``,
    # ``my_authorized_keys``, ``my_pgpass``, ``my_kubeconfig``, and
    # ``my_env.production``.  Tokens must be separated by a filename
    # boundary so benign names like ``notes.txt`` / ``src/app.py`` stay
    # allowed while embedded secret segments are still classified.
    if re.search(
        r"(?:^|[._-])(?:id[_-]?(?:rsa|ed25519|ecdsa|dsa)|idrsa)(?:$|[._-])",
        base,
    ):
        return "secret"
    if re.search(r"(?:^|[._-])authorized_keys\d*(?:$|[._-])", base):
        return "secret"
    if re.search(r"(?:^|[._-])\.?pgpass(?:$|[._-])", base):
        return "secret"
    if re.search(r"(?:^|[._-])kubeconfig(?:$|[._-])", base):
        return "secret"
    if re.search(
        r"(?:^|[._-])(?:credentials?|secrets|tokens?)(?:$|[._-])", base
    ):
        return "secret"
    if re.search(r"(?:^|[._-])(?:env|environment)(?:$|[._-])", base):
        return "secret"
    if base in {"pgpass", "pgpass.conf"}:
        return "secret"
    # Config-like names with optional prefixes and backup suffixes
    # (``my_config.json``, ``my_harness.config.json``,
    # ``my_opencode.json``, ``my_appsettings.Development.json``).
    if re.match(r"^appsettings(?:\.[^/]+)?\.jsonc?$", base):
        return "config"
    if re.search(r"(?:^|[._-])appsettings(?:\.[^/]+)?\.jsonc?$", base):
        return "config"
    if re.match(r"^(?:config|settings)(?:\.[^/]+)?\.jsonc?$", base):
        return "config"
    if re.search(r"(?:^|[._-])(?:config|settings)(?:\.[^/]+)?\.jsonc?$", base):
        return "config"
    if base in SENSITIVE_CONFIG_NAMES:
        return "config"
    if re.search(r"(?:^|[._-])harness\.config\.jsonc?$", base):
        return "config"
    if re.search(r"(?:^|[._-])opencode\.jsonc?(?:$|[._-])", base):
        return "config"
    if base in {"harness.config.json", "harness.config.jsonc"}:
        return "config"
    if base.startswith(("opencode.json", "opencode.jsonc")):
        return "config"
    return None


def is_sensitive_secret_name(
    basename: str, *, path_parts: Sequence[str] | None = None
) -> bool:
    return sensitive_name_kind(basename, path_parts=path_parts) == "secret"

# Files that are always denied for writes (and deletes via the write policy).
SENSITIVE_CONFIG_NEVER_WRITE: tuple[str, ...] = (
    "**/opencode.json",
    "**/opencode.jsonc",
)

# Basenames whose origin should use fail-closed redaction inside the vault
# (including low-entropy token-like values) because they commonly hold
# credentials or test fixtures with secret values.
SENSITIVE_ORIGIN_NAMES: frozenset[str] = frozenset(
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
        ".git/config",
        "notes.txt",
        "generic.txt",
    }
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
    *SENSITIVE_CONFIG_NEVER_WRITE,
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
    "config.json",
    "**/config.json",
    "config.jsonc",
    "**/config.jsonc",
    "settings.json",
    "**/settings.json",
    "appsettings.json",
    "**/appsettings.json",
)

_SHORT_NAME_RE = re.compile(r"~\d+(?:\.|$)")


def normalize_for_guard(text: str) -> str:
    """Normalize Unicode and strip invisible format/bidi characters."""
    normalized = unicodedata.normalize("NFKC", str(text))
    return "".join(
        ch
        for ch in normalized
        if unicodedata.category(ch) != "Cf"
        and ch not in {"\u200b", "\u200c", "\u200d", "\u2060", "\ufeff", "\u00ad"}
    )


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


def validate_raw_path(path: str | os.PathLike[str]) -> str | None:
    """Public raw-path validator used before any normalization (delete tool)."""
    raw = os.fspath(path)
    if not isinstance(raw, str):
        raise TypeError("path must be str or os.PathLike[str]")
    return _validate_raw_path(raw)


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
    abs_posix = normalize_for_guard(canonical.replace("\\", "/"))
    paths = [abs_posix]
    try:
        rel = os.path.relpath(canonical, root_canonical)
    except ValueError:
        rel = None
    if rel is not None and rel != os.curdir and not rel.startswith(os.pardir + os.sep):
        if rel != os.pardir:
            paths.append(normalize_for_guard(rel.replace("\\", "/")))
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


def _is_literal_config_value(value: Any) -> bool:
    if not isinstance(value, str):
        return False
    text = value.strip()
    if not text:
        return False
    lowered = text.lower()
    if lowered.startswith(("{env:", "{auth:", "[sec_", "$", "%")):
        return False
    if lowered in {
        "true",
        "false",
        "null",
        "none",
        "undefined",
        "changeme",
        "placeholder",
        "redacted",
    }:
        return False
    return True


def _config_file_has_literal_key(canonical: str) -> bool:
    """Return True when a JSON/JSONC config contains a literal secret value.

    Reused for ``harness.config.*`` and generic sensitive JSON/JSONC configs:
    recursively inspects mappings/lists for secret-like keys (``api_key``,
    ``token``, ``password``, ``credentials``...) whose value is a literal
    string rather than an ``{env:...}``/``{auth:...}`` reference or vault
    placeholder.
    """
    try:
        data = load_raw_config(canonical)
    except Exception:
        return False
    try:
        from delta_harness.compiler.vault import _is_sensitive_json_key
    except Exception:  # pragma: no cover - defensive
        _is_sensitive_json_key = lambda key: key.lower() in {  # type: ignore[assignment]
            "api_key",
            "token",
            "secret",
            "password",
            "credentials",
        }

    def walk(node: Any) -> bool:
        if isinstance(node, Mapping):
            for key, value in node.items():
                if isinstance(key, str) and _is_sensitive_json_key(key):
                    if _is_literal_config_value(value):
                        return True
                if walk(value):
                    return True
            return False
        if isinstance(node, (list, tuple)):
            return any(walk(item) for item in node)
        return False

    return walk(data)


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


class PathDenied(PathGuardError, ToolDenied):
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
        configured_deny = tuple(
            deny_paths if deny_paths is not None else DEFAULT_DENY_PATTERNS
        )
        self._deny_patterns = tuple(
            dict.fromkeys((*configured_deny, *BUILTIN_DENY_PATTERNS))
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

        # Hardlinks alias files that may live outside the workspace (or let a
        # sibling name mutate this one); fail closed for any multi-link file.
        try:
            file_stat = os.stat(canonical)
        except OSError:
            file_stat = None
        if (
            file_stat is not None
            and stat.S_ISREG(file_stat.st_mode)
            and int(getattr(file_stat, "st_nlink", 1) or 1) > 1
        ):
            return PathCheckResult(
                canonical_path=canonical,
                operation=operation,
                decision="deny",
                reason="hardlink",
            )

        normalized_canonical = normalize_for_guard(canonical)
        parts = [part for part in normalized_canonical.replace("\\", "/").split("/") if part]
        basename = (parts[-1] if parts else "").lower()
        lower_parts = [part.lower() for part in parts]
        sensitive_kind = sensitive_name_kind(basename, path_parts=lower_parts)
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
            elif sensitive_kind == "secret":
                return PathCheckResult(
                    canonical_path=canonical,
                    operation=operation,
                    decision="deny",
                    reason="sensitive_secret",
                    matched_pattern=basename,
                )
            elif sensitive_kind == "config" or basename in SENSITIVE_CONFIG_NAMES:
                if _config_file_has_literal_key(canonical):
                    return PathCheckResult(
                        canonical_path=canonical,
                        operation=operation,
                        decision="deny",
                        reason="config_contains_key",
                    )
                return PathCheckResult(
                    canonical_path=canonical,
                    operation=operation,
                    decision="confirm",
                    reason="sensitive_config",
                    matched_pattern=basename,
                )
            if any(part == ".git" for part in lower_parts):
                return PathCheckResult(
                    canonical_path=canonical,
                    operation=operation,
                    decision="confirm",
                    reason="protected_path",
                    matched_pattern=".git",
                )
            if any(part == ".delta_harness" for part in lower_parts):
                if (
                    basename == "auth.json"
                    or basename.endswith(
                        (
                            ".db",
                            ".sqlite",
                            ".sqlite3",
                            ".db-wal",
                            ".db-shm",
                            ".db-journal",
                            ".sqlite-wal",
                            ".sqlite-shm",
                            ".sqlite-journal",
                            ".key",
                            ".pem",
                            ".pfx",
                        )
                    )
                    or basename in {"ledger.json", "secrets.json", "credentials.json"}
                ):
                    return PathCheckResult(
                        canonical_path=canonical,
                        operation=operation,
                        decision="deny",
                        reason="delta_harness_sensitive",
                    )
                return PathCheckResult(
                    canonical_path=canonical,
                    operation=operation,
                    decision="confirm",
                    reason="delta_harness_read",
                    matched_pattern=".delta_harness",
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
            if sensitive_kind == "secret":
                return PathCheckResult(
                    canonical_path=canonical,
                    operation=operation,
                    decision="deny",
                    reason="sensitive_secret",
                    matched_pattern=basename,
                )
            if sensitive_kind == "config" or basename in SENSITIVE_CONFIG_NAMES:
                if _config_file_has_literal_key(canonical):
                    return PathCheckResult(
                        canonical_path=canonical,
                        operation=operation,
                        decision="deny",
                        reason="config_contains_key",
                        matched_pattern=basename,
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
            if sensitive_kind == "config" or basename in SENSITIVE_CONFIG_NAMES:
                return PathCheckResult(
                    canonical_path=canonical,
                    operation=operation,
                    decision="confirm",
                    reason="sensitive_config",
                    matched_pattern=basename,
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
    if "a" in mode:
        flags |= os.O_APPEND
    if "b" in mode and hasattr(os, "O_BINARY"):
        flags |= os.O_BINARY

    raw = os.fspath(path)
    for_create = "w" in mode or "a" in mode
    if "x" in mode:
        fd = os.open(raw, flags | os.O_CREAT | os.O_EXCL, 0o666)
    elif for_create:
        try:
            fd = os.open(raw, flags, 0o666)
        except FileNotFoundError:
            if os.path.lexists(raw):
                raise PathDenied(
                    f"refusing to create through an existing link: {path}",
                    PathCheckResult(
                        canonical_path="",
                        operation=operation,
                        decision="deny",
                        reason="link_not_allowed",
                    ),
                )
            try:
                fd = os.open(raw, flags | os.O_CREAT | os.O_EXCL, 0o666)
            except FileExistsError as exc:
                raise PathDenied(
                    f"refusing to create over a concurrently created path: {path}",
                    PathCheckResult(
                        canonical_path="",
                        operation=operation,
                        decision="deny",
                        reason="create_race",
                    ),
                ) from exc
    else:
        fd = os.open(raw, flags, 0o666)
    try:
        opened_stat = os.fstat(fd)
        if not stat.S_ISREG(opened_stat.st_mode):
            raise PathDenied(
                f"handle re-check denied (not_regular): {path}",
                PathCheckResult(
                    canonical_path="",
                    operation=operation,
                    decision="deny",
                    reason="not_regular",
                ),
            )
        if int(getattr(opened_stat, "st_nlink", 1) or 1) > 1:
            raise PathDenied(
                f"handle re-check denied (hardlink): {path}",
                PathCheckResult(
                    canonical_path="",
                    operation=operation,
                    decision="deny",
                    reason="hardlink",
                ),
            )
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
