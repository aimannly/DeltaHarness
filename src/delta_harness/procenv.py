"""Safe subprocess environment helpers.

All subprocesses spawned by DeltaHarness must receive ``PYTHONUTF8=1`` and a
clean environment: API keys / tokens / secrets / cloud credentials are
stripped while required Windows system variables are preserved.
"""

from __future__ import annotations

import os
import re
from collections.abc import Mapping

_SENSITIVE_NAME_RE = re.compile(
    r"(?:^|_)(?:KEY|TOKEN|SECRET|PASSWORD|PASSWD|CREDENTIALS?)(?:$|_)",
    re.IGNORECASE,
)
_SENSITIVE_PREFIXES = ("AWS_", "OPENAI_")

# Variables Windows and common shells/tools need to function.
_REQUIRED_WINDOWS_VARS = (
    "SYSTEMROOT",
    "WINDIR",
    "SYSTEMDRIVE",
    "COMSPEC",
    "PATHEXT",
    "PATH",
    "TEMP",
    "TMP",
    "USERPROFILE",
    "HOMEDRIVE",
    "HOMEPATH",
    "APPDATA",
    "LOCALAPPDATA",
    "PROGRAMDATA",
    "PROGRAMFILES",
    "PROGRAMFILES(X86)",
    "COMMONPROGRAMFILES",
    "COMMONPROGRAMFILES(X86)",
    "OS",
    "NUMBER_OF_PROCESSORS",
    "PROCESSOR_ARCHITECTURE",
    "USERNAME",
    "USERDOMAIN",
)


def is_sensitive_env_name(name: str) -> bool:
    """Return True when an environment variable name may carry credentials."""
    upper = name.upper()
    if upper.startswith(_SENSITIVE_PREFIXES):
        return True
    return bool(_SENSITIVE_NAME_RE.search(upper))


# Environment variables allowed to pass to subprocesses (strict allowlist).
_ALLOWED_ENV_NAMES = frozenset(
    {
        # Windows / PowerShell essentials
        "SYSTEMROOT",
        "WINDIR",
        "SYSTEMDRIVE",
        "COMSPEC",
        "PATHEXT",
        "PATH",
        "TEMP",
        "TMP",
        "USERPROFILE",
        "HOMEDRIVE",
        "HOMEPATH",
        "APPDATA",
        "LOCALAPPDATA",
        "PROGRAMDATA",
        "PROGRAMFILES",
        "PROGRAMFILES(X86)",
        "COMMONPROGRAMFILES",
        "COMMONPROGRAMFILES(X86)",
        "OS",
        "NUMBER_OF_PROCESSORS",
        "PROCESSOR_ARCHITECTURE",
        "USERNAME",
        "USERDOMAIN",
        "PSMODULEPATH",
        # POSIX essentials
        "HOME",
        "USER",
        "LOGNAME",
        "SHELL",
        "TERM",
        "TMPDIR",
        "LANG",
        "LC_ALL",
        "LC_CTYPE",
        "TZ",
    }
)


def clean_env(extra: Mapping[str, str] | None = None) -> dict[str, str]:
    """Return a minimal allowlisted environment without credentials.

    Only OS/shell-essential variables are carried over (no ``PYTHONPATH``,
    ``PYTHONHOME``, ``PYTHONSTARTUP``, ``PYTEST_*`` or arbitrary application
    secrets); ``PYTHONUTF8=1`` is always set.
    """
    env = {
        key: value
        for key, value in os.environ.items()
        if key.upper() in _ALLOWED_ENV_NAMES and not is_sensitive_env_name(key)
    }

    # Make sure the essential Windows variables survive even if a caller runs
    # with a deliberately minimal environment.
    for key in _REQUIRED_WINDOWS_VARS:
        if key not in env and key in os.environ and not is_sensitive_env_name(key):
            env[key] = os.environ[key]
    if os.name == "nt" and "SYSTEMROOT" not in env and "WINDIR" in env:
        env["SYSTEMROOT"] = env["WINDIR"]

    env["PYTHONUTF8"] = "1"
    if extra:
        for key, value in extra.items():
            if is_sensitive_env_name(key):
                raise ValueError(f"refusing to inject sensitive env var: {key}")
            env[key] = str(value)
    return env
