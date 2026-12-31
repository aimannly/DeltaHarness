"""Shell tool with mandatory manual confirmation and clean environment (FR-12)."""

from __future__ import annotations

import os
import re
import sqlite3
import subprocess
import unicodedata
from collections.abc import Mapping
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from delta_harness.compiler.jit_rules import sanitize_untrusted_text
from delta_harness.compiler.vault import (
    PLACEHOLDER_RE,
    LocalTokenVault,
    _is_safe_literal_token,
    _looks_like_low_entropy_token,
    _looks_like_path_value,
)
from delta_harness.config import load_config
from delta_harness.procenv import clean_env
from delta_harness.providers import (
    configured_key_env_names,
    host_matches_allowlist,
    normalize_allowlist_entries,
)
from delta_harness.tools import receipts
from delta_harness.tools.base import (
    ConfirmFn,
    ToolDenied,
    ToolError,
    ephemeral_ledger,
    require_confirmation,
)
from delta_harness.tools.path_guard import (
    sensitive_name_kind,
    validate_raw_path,
)

# Unicode bidirectional control characters (marks, embeddings, overrides,
# isolates, and deprecated bidi format controls).
_BIDI_CONTROL_CHARS = frozenset(
    "\u061c\u200e\u200f"
    "\u202a\u202b\u202c\u202d\u202e"
    "\u2066\u2067\u2068\u2069"
    "\u206a\u206b\u206c\u206d\u206e\u206f"
)


def _normalize_and_validate_command(command: str) -> str:
    """Normalize CRLF to LF and reject dangerous control/bidi characters."""
    normalized = str(command).replace("\r\n", "\n")
    for char in normalized:
        if char in ("\n", "\t"):
            continue
        if unicodedata.category(char) == "Cc":
            raise ToolError(
                "shell command contains forbidden control character "
                f"U+{ord(char):04X}",
                code="unsafe_command",
            )
        if char in _BIDI_CONTROL_CHARS:
            raise ToolError(
                "shell command contains forbidden bidi character "
                f"U+{ord(char):04X}",
                code="unsafe_command",
            )
    return normalized


def _load_cfg(config: Mapping[str, Any] | None) -> Mapping[str, Any] | None:
    if config is not None:
        return config
    try:
        return load_config()
    except (FileNotFoundError, ValueError):
        return None


_NETWORK_COMMAND_RE = re.compile(
    r"(?ix)"
    r"(?:\b(?:invoke-webrequest|invoke-restmethod|iwr|irm|start-bitstransfer|"
    r"send-mailmessage|test-netconnection|resolve-dnsname|"
    r"curl|wget|ssh|scp|sftp|nc|ncat|netcat|telnet|ftp|"
    r"requests|urllib|httpx|aiohttp|paramiko|ftplib|smtplib|"
    r"webclient|httpclient|tcpclient|udpclient|httpserver)\b|"
    r"\b(?:system\.net|net\.sockets|http\.client|socket\.socket)\b|"
    r"\b(?:https?|ftp|wss?|gopher)://)"
)
_URL_RE = re.compile(
    r"(?i)(?:https?|ftp|wss?|gopher)://[^\s'\"<>()]+"
)
_SHELL_OBFUSCATION_RE = re.compile(
    r"(?ix)"
    r"(?:"
    r"\b(?:invoke-expression|iex|frombase64string|downloadstring|"
    r"downloadfile|scriptblock\]::create|certutil\s+-decode|bitsadmin|"
    r"mshta|regsvr32|rundll32|wscript|cscript)\b"
    r"|(?:^|\s)-(?:encodedcommand|enc)\b"
    r"|(?:^|\s)-(?:executionpolicy|ep|exec)\s+(?:bypass|unrestricted)\b"
    r"|(?:^|\s)-(?:w|windowstyle)\s+hidden\b"
    r")"
)
_SCRIPT_FILE_INVOCATION_RE = re.compile(
    r"(?ix)\b(?:powershell|pwsh)(?:\.exe)?\b[^\r\n;|&]*"
    r"(?:^|\s)-(?:file|f)\b"
)
_DYNAMIC_PATH_ENV_RE = re.compile(
    r"(?ix)(?:"
    r"\$env:(?:temp|tmp|userprofile|home|appdata|localappdata|public|"
    r"onedrive|systemroot|windir|programfiles|programfiles\(x86\)|"
    r"programdata|pshome|psscriptroot)\b"
    r"|%(?:temp|tmp|userprofile|home|appdata|localappdata|public|"
    r"onedrive|systemroot|windir|programfiles|programfiles\(x86\)|"
    r"programdata)%"
    r"|\$(?:home|psscriptroot)\b"
    r")"
)
_DYNAMIC_PATH_CTOR_RE = re.compile(
    r"(?ix)(?:\b(?:join-path|resolve-path|convert-path|split-path)\b|"
    r"getfullpath|gettemppath|gettempfilename|getfolderpath|"
    r"path\]::combine)"
)
_FILE_OPERATION_RE = re.compile(
    r"(?ix)\b(?:get-content|set-content|add-content|clear-content|out-file|"
    r"get-childitem|copy-item|move-item|remove-item|new-item|rename-item|"
    r"get-item|test-path|import-csv|export-csv|select-string|out-file|"
    r"type|copy|move|del|erase|dir|cd|chdir|pushd|popd|set-location|"
    r"get-content|gc|cat)\b"
)
_VARIABLE_REFERENCE_RE = re.compile(
    r"(?:\$(?:env:)?[A-Za-z_][A-Za-z0-9_:]*|%[A-Za-z_][A-Za-z0-9_]*%)"
)
_PLAIN_TOKEN_RE = re.compile(
    r"(?<![A-Za-z0-9_./+=-])[A-Za-z0-9_./+=-]{12,128}(?![A-Za-z0-9_./+=-])"
)
_SENSITIVE_SHELL_FILE_RE = re.compile(
    r"(?ix)"
    r"(?<![A-Za-z0-9_$.-])"
    r"(?:"
    r"\.env(?:\.[A-Za-z0-9_-]+)?|"
    r"local\.env|environment\.json|auth\.json|"
    r"harness\.config\.jsonc?|opencode\.jsonc?|"
    r"credentials\.jsonc?|secrets\.jsonc?|tokens\.(?:txt|json)|"
    r"id_rsa|id_ed25519|id_ecdsa|id_dsa|"
    r"\.npmrc|\.netrc|\.git-credentials|\.git[/\\]config|\.delta_harness|"
    r"env"
    r")"
    r"(?![A-Za-z0-9_.:-])"
)
_TOKEN_RE = re.compile(r"'[^']*'|\"[^\"]*\"|[^\s;|&<>()]+")
_DRIVE_RE = re.compile(r"^[A-Za-z]:[\\/]")
_HOSTISH_RE = re.compile(
    r"(?i)(?<![A-Za-z0-9_.-])"
    r"(?:localhost|(?:\d{1,3}\.){3}\d{1,3}|"
    r"(?:0x[0-9a-f]{1,8}|[0-9]{1,10})(?:\.[0-9]+){0,3}|"
    r"\[[0-9a-f:]+\]|[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)+)"
    r"(?![A-Za-z0-9_.-])"
)
_PATH_EXTENSIONS = (
    ".txt",
    ".json",
    ".jsonc",
    ".md",
    ".log",
    ".py",
    ".js",
    ".ts",
    ".ps1",
    ".bat",
    ".cmd",
    ".env",
    ".ini",
    ".toml",
    ".yaml",
    ".yml",
    ".xml",
    ".csv",
    ".sql",
    ".sh",
    ".cfg",
    ".conf",
    ".pem",
    ".key",
    ".db",
)


def _shell_network_allowlist(config: Mapping[str, Any] | None) -> list[str]:
    if not isinstance(config, Mapping):
        return []
    entries: list[str] = []
    tools = config.get("tools")
    if isinstance(tools, Mapping):
        shell_cfg = tools.get("shell")
        if isinstance(shell_cfg, Mapping):
            for key in ("allowlist", "network_allowlist"):
                raw = shell_cfg.get(key)
                if raw:
                    entries.extend(
                        normalize_allowlist_entries(raw, f"tools.shell.{key}")
                    )
        raw = tools.get("shell_network_allowlist")
        if raw:
            entries.extend(
                normalize_allowlist_entries(raw, "tools.shell_network_allowlist")
            )
    runtime = config.get("runtime")
    if isinstance(runtime, Mapping):
        raw = runtime.get("shell_network_allowlist")
        if raw:
            entries.extend(
                normalize_allowlist_entries(raw, "runtime.shell_network_allowlist")
            )
    return list(dict.fromkeys(entries))


def _is_within_workspace(path: Path, root: Path) -> bool:
    try:
        candidate = os.path.normcase(os.path.realpath(path))
        base = os.path.normcase(os.path.realpath(root))
        return os.path.commonpath((candidate, base)) == base
    except (OSError, ValueError):
        return False


def _path_candidate_tokens(command: str) -> list[str]:
    tokens: list[str] = []
    for match in _TOKEN_RE.finditer(command):
        raw = match.group(0)
        quoted = raw[:1] in {"'", '"'} and raw[-1:] == raw[:1]
        token = raw[1:-1] if quoted else raw
        if not token:
            continue
        if "://" in token:
            continue
        # Redirections attached to a token (``echo PWNED> file``).
        parts = re.split(r"(?<![<>])(?:>>|>|<)(?![<>])", token)
        for part in parts:
            cleaned = part.strip().strip("'\"")
            if not cleaned:
                continue
            # PowerShell -Param:value / -Param=value forms.
            if cleaned.startswith("-") and ("=" in cleaned or ":" in cleaned):
                separator = "=" if "=" in cleaned else ":"
                tail = cleaned.split(separator, 1)[1]
                if tail:
                    tokens.append(tail)
                continue
            tokens.append(cleaned)
    return tokens


def _normalize_shell_command_for_guard(command: str) -> str:
    """Return a de-obfuscated view for static policy checks (not execution)."""
    view = command
    # PowerShell backtick escapes (``ie`x`` / ``-ep `bypass``).
    view = view.replace("`", "")
    # cmd caret escapes (``^i^ex``).
    view = view.replace("^", "")
    return view


def _shell_command_is_obfuscated(command: str) -> str | None:
    view = _normalize_shell_command_for_guard(command)
    for candidate in (command, view):
        match = _SHELL_OBFUSCATION_RE.search(candidate)
        if match is not None:
            return match.group(0).strip()
    if _SCRIPT_FILE_INVOCATION_RE.search(view):
        return "powershell -File script execution"
    # cmd environment-variable command construction (``set X=... & %X%``).
    variables: dict[str, str] = {}
    for set_match in re.finditer(
        r"(?ix)\bset\s+([A-Za-z_][A-Za-z0-9_]*)=(.*?)(?=\s*(?:&&|&|\||;|$))",
        view,
    ):
        name = set_match.group(1).upper()
        value = set_match.group(2).strip().strip('"')
        value = re.sub(
            r"%([A-Za-z_][A-Za-z0-9_]*)%",
            lambda m: variables.get(m.group(1).upper(), m.group(0)),
            value,
        )
        variables[name] = value
    if variables:
        expanded = re.sub(
            r"%([A-Za-z_][A-Za-z0-9_]*)%",
            lambda m: variables.get(m.group(1).upper(), m.group(0)),
            view,
        )
        obf = _SHELL_OBFUSCATION_RE.search(expanded)
        if obf is not None:
            return obf.group(0).strip()
        if re.search(
            r"(?ix)\bset\s+[A-Za-z_][A-Za-z0-9_]*\s*=[^\r\n&|]*[&|]"
            r"[\s\S]*%[A-Za-z_][A-Za-z0-9_]*%",
            view,
        ):
            return "environment-variable command construction"
    return None


def _validate_shell_paths_and_secrets(
    command: str,
    *,
    workspace: str | os.PathLike[str] | None,
    vault: LocalTokenVault,
) -> bool:
    """Static default-deny for outside-workspace paths and secret-file access.

    Returns True when the command references a secret environment variable
    (for an exposure warning; child env is cleaned separately).  This is a
    best-effort pre-execution guard, not an OS sandbox.
    """
    root = Path(workspace).resolve() if workspace is not None else Path.cwd().resolve()
    guard_view = _normalize_shell_command_for_guard(command)

    # 1) Explicit sensitive filenames anywhere in the command (even without a
    # path separator, e.g. ``Get-Content .env``).  Normalized for backup
    # suffixes/case near-misses (``id_rsa.bak``, ``idrsa.bak``, ``secrets.py``).
    for token in _path_candidate_tokens(command):
        base = token.replace("\\", "/").rsplit("/", 1)[-1]
        if not base:
            continue
        kind = sensitive_name_kind(base)
        if kind is not None:
            raise ToolError(
                "secret exposure blocked: shell command references a protected "
                f"secret/config path ({base})",
                code="shell_secret_access",
            )
    secret_match = _SENSITIVE_SHELL_FILE_RE.search(guard_view)
    if secret_match is not None:
        raise ToolError(
            "secret exposure blocked: shell command references a protected "
            f"secret/config path ({secret_match.group(0)})",
            code="shell_secret_access",
        )

    # 2) Dynamic path construction (``$env:TEMP``, ``Join-Path``, ``%TEMP%``,
    # ``[IO.Path]::GetFullPath``, pipeline copies, ``cmd cd``) cannot be
    # verified against the workspace root, so fail closed before execution.
    if _DYNAMIC_PATH_ENV_RE.search(guard_view):
        raise ToolDenied(
            "shell path denied (unknown_path_variable): dynamic environment "
            "path cannot be verified against the workspace",
            code="path_denied",
        )
    if _DYNAMIC_PATH_CTOR_RE.search(guard_view) and (
        _FILE_OPERATION_RE.search(guard_view)
        or _VARIABLE_REFERENCE_RE.search(guard_view)
    ):
        raise ToolDenied(
            "shell path denied (unknown_path_variable): dynamically constructed "
            "file path cannot be verified against the workspace",
            code="path_denied",
        )
    if re.search(
        r"(?ix)(?:\bcd\b|\bset-location\b|\bpushd\b|\bchdir\b)[^\r\n;|&]*"
        r"(?:%[A-Za-z_]|\$env:|\$[A-Za-z_])",
        guard_view,
    ):
        raise ToolDenied(
            "shell path denied (unknown_path_variable): directory change to a "
            "dynamic location cannot be verified",
            code="path_denied",
        )
    if _FILE_OPERATION_RE.search(guard_view) and _VARIABLE_REFERENCE_RE.search(
        guard_view
    ):
        raise ToolDenied(
            "shell path denied (unknown_path_variable): file operation uses "
            "unverified dynamic path/variable",
            code="path_denied",
        )

    for raw_token in _path_candidate_tokens(guard_view):
        token = raw_token.strip()
        if not token or token in {".", ".."}:
            if token == "..":
                raise ToolDenied(
                    "shell path denied (outside_workspace): ..",
                    code="path_denied",
                )
            continue
        lowered = token.lower()
        if lowered.startswith(("http://", "https://", "ftp://", "wss://", "ws://")):
            continue
        if token.startswith("-"):
            continue
        if token.startswith("/") and len(token) <= 4 and not token.startswith("//"):
            # POSIX-style switch such as /c, /s on cmd/PowerShell commands.
            continue
        looks_path_like = (
            "\\" in token
            or "/" in token
            or _DRIVE_RE.match(token) is not None
            or token.startswith("..")
            or lowered.endswith(_PATH_EXTENSIONS)
        )
        if not looks_path_like:
            continue
        if token.startswith(("$", "%")) or "$env:" in lowered or "%" in token or "$(" in token:
            raise ToolDenied(
                "shell path denied (unknown_path_variable): "
                f"cannot verify dynamic path {token}",
                code="path_denied",
            )
        invalid = validate_raw_path(token)
        if invalid is not None:
            raise ToolDenied(
                f"shell path denied (invalid_path:{invalid}): {token}",
                code="path_denied",
            )
        if token.startswith("~"):
            candidate = Path(os.path.expanduser(token))
        elif Path(token).is_absolute() or _DRIVE_RE.match(token):
            candidate = Path(token)
        else:
            candidate = root / token
        if not _is_within_workspace(candidate, root):
            raise ToolDenied(
                f"shell path denied (outside_workspace): {token}",
                code="path_denied",
            )
        try:
            resolved_candidate = Path(os.path.realpath(candidate))
        except OSError:
            resolved_candidate = candidate
        if resolved_candidate.is_file():
            try:
                if resolved_candidate.stat().st_size <= 512_000:
                    data = resolved_candidate.read_bytes()
                    if b"\x00" not in data[:4096]:
                        text = data.decode("utf-8", errors="replace")
                        scrubbed = vault.scrub(text, origin_path=resolved_candidate)
                        if scrubbed.text != text:
                            raise ToolError(
                                "secret exposure blocked: shell command references "
                                "a file containing secret-like data "
                                f"({token})",
                                code="shell_secret_access",
                            )
                        if _contains_low_entropy_token(text):
                            raise ToolError(
                                "secret exposure blocked: shell command references "
                                "a file containing low-entropy token-like data "
                                f"({token})",
                                code="shell_secret_access",
                            )
            except ToolError:
                raise
            except OSError:
                pass

    env_configured = set(configured_key_env_names(None))
    env_configured.update({"NINE_ROUTER_API_KEY"})
    lowered_command = command.lower()
    secret_env_ref = any(
        name.lower() in lowered_command for name in env_configured if name
    )
    return secret_env_ref


def _contains_low_entropy_token(text: str) -> bool:
    """Detect standalone token-like low-entropy values (non-prose, no IDs)."""
    for match in _PLAIN_TOKEN_RE.finditer(text):
        token = match.group(0)
        if _looks_like_path_value(token) or _is_safe_literal_token(token):
            continue
        if _looks_like_low_entropy_token(token):
            return True
    return False


def _redact_shell_plain_low_entropy(text: str, vault: LocalTokenVault) -> str:
    if not text:
        return text
    found: list[str] = []
    for match in _PLAIN_TOKEN_RE.finditer(text):
        token = match.group(0)
        if _looks_like_path_value(token) or _is_safe_literal_token(token):
            continue
        if _looks_like_low_entropy_token(token):
            found.append(token)
    if not found:
        return text
    for token in sorted(set(found), key=len, reverse=True):
        vault.register_secret(token)
    return vault.scrub(text).text


def _enforce_shell_network_policy(
    command: str,
    *,
    config: Mapping[str, Any] | None,
) -> None:
    from delta_harness.tools.web import (
        _is_noncanonical_ipv4_host,
        _is_public_address,
        _validate_web_url_parts,
    )

    allowlist = _shell_network_allowlist(config)
    guard_view = _normalize_shell_command_for_guard(command)
    if _VARIABLE_REFERENCE_RE.search(guard_view) or re.search(
        r"""(?ix)(?:['"][^'"]*https?://[^'"]*['"]\s*\+|"""
        r"""(?:\+|\.join\b)[^\r\n]{0,80}https?://)""",
        guard_view,
    ):
        raise ToolError(
            "shell network egress denied: dynamic or unverified network URL "
            "construction is not allowed",
            code="shell_network_denied",
        )
    urls = [match.group(0).rstrip(".,;") for match in _URL_RE.finditer(guard_view)]
    targets: list[str] = []
    if urls:
        for url in urls:
            try:
                _, parsed, host, _, _ = _validate_web_url_parts(url)
            except ToolError as exc:
                raise ToolError(
                    "shell network egress denied: "
                    f"{exc.message}",
                    code="shell_network_denied",
                ) from exc
            if not allowlist or not host_matches_allowlist(host, allowlist):
                raise ToolError(
                    "shell network egress denied: host "
                    f"{host!r} is not in tools.shell.network_allowlist "
                    "(shell egress is disabled by default)",
                    code="shell_network_denied",
                )
            targets.append(host)
    else:
        hosts = [
            match.group(0).strip("[]")
            for match in _HOSTISH_RE.finditer(guard_view)
            if match.group(0).lower() not in {"system.net", "net.sockets"}
        ]
        for host in hosts:
            lowered = host.lower().rstrip(".")
            if (
                lowered in {"localhost", "localhost.localdomain"}
                or lowered.endswith(".localdomain")
                or lowered.endswith(".local")
                or lowered.endswith(".internal")
                or lowered.startswith("127.")
                or lowered == "::1"
                or _is_noncanonical_ipv4_host(lowered)
                or not _is_public_address(lowered)
            ):
                raise ToolError(
                    "shell network egress denied: non-public or invalid "
                    f"network target {host!r}",
                    code="shell_network_denied",
                )
            if not allowlist or not host_matches_allowlist(lowered, allowlist):
                raise ToolError(
                    "shell network egress denied: target "
                    f"{lowered!r} is not in tools.shell.network_allowlist",
                    code="shell_network_denied",
                )
            targets.append(lowered)
        if not targets:
            raise ToolError(
                "shell network egress denied: network-capable command has no "
                "verifiable target; configure tools.shell.network_allowlist",
                code="shell_network_denied",
            )


def _command_argv(command: str) -> list[str]:
    if os.name == "nt":
        return [
            "powershell.exe",
            "-NoProfile",
            "-NonInteractive",
            "-Command",
            command,
        ]
    return ["/bin/sh", "-c", command]


def shell(
    command: str,
    timeout_sec: int = 60,
    *,
    vault: LocalTokenVault | None = None,
    conn: sqlite3.Connection | None = None,
    session_id: str = "session-1",
    config: Mapping[str, Any] | None = None,
    workspace: str | os.PathLike[str] | None = None,
    confirm_fn: ConfirmFn | None = None,
    epoch_number: int = 1,
    lane: str = "executor",
    turn_id: int | None = None,
) -> str:
    """Run a shell command after confirmation; output always goes through receipts."""
    vault = vault if vault is not None else LocalTokenVault()
    cfg = _load_cfg(config)
    command = _normalize_and_validate_command(command)

    if PLACEHOLDER_RE.search(command):
        raise ToolError(
            "shell arguments must never contain vault placeholders [SEC_XX]",
            code="placeholder_forbidden",
        )
    try:
        vault.restore_for_shell(command)
    except Exception as exc:  # WriteBackViolation
        raise ToolError(str(exc), code="placeholder_forbidden") from exc

    secret_env_reference = _validate_shell_paths_and_secrets(
        command,
        workspace=workspace,
        vault=vault,
    )
    obfuscation_match = _shell_command_is_obfuscated(command)
    if obfuscation_match is not None:
        raise ToolError(
            "shell obfuscation/encoded invocation denied: "
            f"{obfuscation_match!r}",
            code="unsafe_command",
        )
    network_capable = _NETWORK_COMMAND_RE.search(command) is not None

    prompt = (
        "Shell command requires manual confirmation (no OS sandbox in v0.1):\n"
        f"  {command}\n"
        f"  timeout: {int(timeout_sec)}s"
    )
    if network_capable:
        prompt += (
            "\n  warning: network-capable command; shell egress policy "
            "(allowlist/default-deny) applies after approval"
        )
    require_confirmation(prompt, confirm_fn)
    if network_capable:
        _enforce_shell_network_policy(command, config=cfg)

    cwd = str(workspace) if workspace is not None else None
    timed_out = False
    child_env = clean_env()
    for name in configured_key_env_names(cfg):
        child_env.pop(name, None)
    if vault is not None and hasattr(vault, "scrub_env"):
        child_env = vault.scrub_env(child_env)
    try:
        completed = subprocess.run(
            _command_argv(command),
            capture_output=True,
            encoding="utf-8",
            errors="replace",
            env=child_env,
            timeout=max(1, int(timeout_sec)),
            cwd=cwd,
            check=False,
        )
        exit_code = int(completed.returncode)
        stdout = completed.stdout or ""
        stderr = completed.stderr or ""
    except subprocess.TimeoutExpired as exc:
        timed_out = True
        exit_code = 124
        stdout = exc.stdout.decode("utf-8", "replace") if isinstance(exc.stdout, bytes) else (exc.stdout or "")
        stderr = (
            exc.stderr.decode("utf-8", "replace")
            if isinstance(exc.stderr, bytes)
            else (exc.stderr or "")
        )
        stderr = (stderr + f"\n[timeout after {int(timeout_sec)}s]").strip()
    except OSError as exc:
        raise ToolError(f"cannot start shell: {exc}", code="shell_error") from exc

    output = stdout
    if stderr:
        if output and not output.endswith("\n"):
            output += "\n"
        output += stderr
    if not output:
        output = f"[no output; exit code {exit_code}]"
    output = _redact_shell_plain_low_entropy(output, vault)

    command_scrubbed = vault.scrub(command)
    owned = False
    receipt_conn = conn
    if receipt_conn is None:
        receipt_conn = ephemeral_ledger(session_id)
        owned = True
    try:
        receipt = receipts.create_receipt(
            receipt_conn,
            vault,
            session_id=session_id,
            tool_name="shell",
            command_or_target=command_scrubbed,
            raw_output=output,
            exit_code=exit_code,
            epoch_number=epoch_number,
            lane=lane,
            turn_id=turn_id,
        )
    finally:
        if owned:
            receipt_conn.close()
    pointer = receipt.pointer
    if timed_out and "timeout" not in pointer.lower():
        pointer += f"\nnote: timed out after {int(timeout_sec)}s"
    if secret_env_reference:
        pointer += (
            "\nnote: secret environment reference detected; child env was "
            "cleaned and secret values are never restored into shell arguments"
        )
    return pointer
